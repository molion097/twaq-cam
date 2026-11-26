// aq_litert: a minimal C shim over the LiteRT 2.3.2 CompiledModel C API for dart:ffi (Android arm64).
//
// One model = one compiled graph with the signature exported by aq.export (litert-torch):
//   inputs  "args_0" image   float32 [1,3,224,224] (NCHW, ImageNet-normalised)
//           "args_1" weather float32 [1,3]         (standardised, order [humidity, temperature, wind_speed])
//   outputs "output_0" value float32 [1], "output_1" class logits float32 [1,k]
// Tensors are matched by NAME; aq_load checks that every tensor is float32 with static dimensions and that the
// shapes are image 1x3x224x224, weather 1x3, value 1 float; inputs are copied only into buffers at least that large.
// A layout or order mismatch therefore fails loudly instead of producing silently wrong numbers.
//
// The model runs on LiteRT's CPU path. aq_init puts the app's native library directory on LD_LIBRARY_PATH so LiteRT
// finds its runtime libraries there.
// Headers: litert/c from github.com/google-ai-edge/LiteRT tag v2.3.2, unchanged (Apache-2.0; see inc/litert/LICENSE).
//
// All functions returning int return 0 on success; aq_last_error() describes the last failure.
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "litert/c/litert_common.h"
#include "litert/c/litert_compiled_model.h"
#include "litert/c/litert_environment.h"
#include "litert/c/litert_model.h"
#include "litert/c/litert_options.h"
#include "litert/c/litert_tensor_buffer.h"
#include "litert/c/litert_tensor_buffer_requirements.h"

#define EXPORT __attribute__((visibility("default"))) __attribute__((used))

static char g_err[512];
static LiteRtEnvironment g_env = NULL;

#define FAIL(...)                                   \
  do {                                              \
    snprintf(g_err, sizeof g_err, __VA_ARGS__);     \
    goto fail;                                      \
  } while (0)
#define CK(call)                                                          \
  do {                                                                    \
    LiteRtStatus s_ = (call);                                             \
    if (s_ != kLiteRtStatusOk) FAIL("%s failed: status %d", #call, (int)s_); \
  } while (0)

enum { IN_IMAGE = 0, IN_WEATHER = 1, N_IN = 2, OUT_VALUE = 0, OUT_LOGITS = 1, N_OUT = 2 };
static const char* IN_NAMES[N_IN] = {"args_0", "args_1"};
static const char* OUT_NAMES[N_OUT] = {"output_0", "output_1"};

typedef struct {
  LiteRtModel model;
  LiteRtOptions options;
  LiteRtCompiledModel compiled;
  LiteRtTensorBuffer in[N_IN];    // ordered as the signature's inputs
  LiteRtTensorBuffer out[N_OUT];  // ordered as the signature's outputs
  int in_slot[N_IN];              // signature position of image / weather
  int out_slot[N_OUT];            // signature position of value / logits
  size_t in_bytes[N_IN], out_bytes[N_OUT];  // by role
} aq_model;

EXPORT const char* aq_last_error(void) { return g_err; }

EXPORT int aq_init(const char* native_lib_dir) {
  if (g_env) return 0;
  if (native_lib_dir && *native_lib_dir) {
    const char* old = getenv("LD_LIBRARY_PATH");
    char buf[4096];
    snprintf(buf, sizeof buf, "%s%s%s", native_lib_dir, (old && *old) ? ":" : "", (old && *old) ? old : "");
    setenv("LD_LIBRARY_PATH", buf, 1);
  }
  CK(LiteRtCreateEnvironment(0, NULL, &g_env));
  return 0;
fail:
  return -1;
}

static int role_of(const char* name, const char** names, int n) {
  for (int i = 0; i < n; i++)
    if (strcmp(name, names[i]) == 0) return i;
  return -1;
}

// Bytes of a float32 tensor with static dimensions; 0 if it is not float32 or has a dynamic dimension.
static size_t tensor_bytes(const LiteRtRankedTensorType* t) {
  if (t->element_type != kLiteRtElementTypeFloat32) return 0;
  size_t n = 4;
  for (unsigned i = 0; i < t->layout.rank; i++) {
    if (t->layout.dimensions[i] <= 0) return 0;
    n *= (size_t)t->layout.dimensions[i];
  }
  return n;
}

EXPORT void aq_free(void* handle) {
  aq_model* m = (aq_model*)handle;
  if (!m) return;
  for (int i = 0; i < N_IN; i++)
    if (m->in[i]) LiteRtDestroyTensorBuffer(m->in[i]);
  for (int i = 0; i < N_OUT; i++)
    if (m->out[i]) LiteRtDestroyTensorBuffer(m->out[i]);
  if (m->compiled) LiteRtDestroyCompiledModel(m->compiled);
  if (m->options) LiteRtDestroyOptions(m->options);
  if (m->model) LiteRtDestroyModel(m->model);
  free(m);
}

// Loads and compiles a model for LiteRT's CPU path.
EXPORT void* aq_load(const char* model_path) {
  aq_model* m = (aq_model*)calloc(1, sizeof(aq_model));
  LiteRtSignature sig;
  LiteRtParamIndex n_in = 0, n_out = 0;
  if (!m) FAIL("out of memory");
  if (!g_env) FAIL("aq_init not called");
  CK(LiteRtCreateModelFromFile(g_env, model_path, &m->model));
  CK(LiteRtCreateOptions(&m->options));
  CK(LiteRtSetOptionsHardwareAccelerators(m->options, kLiteRtHwAcceleratorCpu));
  CK(LiteRtCreateCompiledModel(g_env, m->model, m->options, &m->compiled));

  CK(LiteRtGetModelSignature(m->model, 0, &sig));
  CK(LiteRtGetNumSignatureInputs(sig, &n_in));
  CK(LiteRtGetNumSignatureOutputs(sig, &n_out));
  if (n_in != N_IN || n_out != N_OUT) FAIL("expected 2 inputs and 2 outputs, model has %d and %d", (int)n_in, (int)n_out);
  for (LiteRtParamIndex i = 0; i < n_in; i++) {
    const char* name = NULL;
    LiteRtTensor t;
    LiteRtRankedTensorType tt;
    LiteRtTensorBufferRequirements req;
    CK(LiteRtGetSignatureInputName(sig, i, &name));
    int r = role_of(name, IN_NAMES, N_IN);
    if (r < 0) FAIL("unexpected input name %s", name);
    CK(LiteRtGetSignatureInputTensorByIndex(sig, i, &t));
    CK(LiteRtGetRankedTensorType(t, &tt));
    CK(LiteRtGetCompiledModelInputBufferRequirements(m->compiled, 0, i, &req));
    CK(LiteRtCreateManagedTensorBufferFromRequirements(g_env, &tt, req, &m->in[i]));
    m->in_slot[r] = (int)i;
    m->in_bytes[r] = tensor_bytes(&tt);
  }
  for (LiteRtParamIndex i = 0; i < n_out; i++) {
    const char* name = NULL;
    LiteRtTensor t;
    LiteRtRankedTensorType tt;
    LiteRtTensorBufferRequirements req;
    CK(LiteRtGetSignatureOutputName(sig, i, &name));
    int r = role_of(name, OUT_NAMES, N_OUT);
    if (r < 0) FAIL("unexpected output name %s", name);
    CK(LiteRtGetSignatureOutputTensorByIndex(sig, i, &t));
    CK(LiteRtGetRankedTensorType(t, &tt));
    CK(LiteRtGetCompiledModelOutputBufferRequirements(m->compiled, 0, i, &req));
    CK(LiteRtCreateManagedTensorBufferFromRequirements(g_env, &tt, req, &m->out[i]));
    m->out_slot[r] = (int)i;
    m->out_bytes[r] = tensor_bytes(&tt);
  }
  if (m->in_bytes[IN_IMAGE] != 4u * 3 * 224 * 224 || m->in_bytes[IN_WEATHER] != 4u * 3)
    FAIL("unexpected input sizes %zu, %zu (need float32 1x3x224x224 and 1x3)", m->in_bytes[IN_IMAGE],
         m->in_bytes[IN_WEATHER]);
  if (m->out_bytes[OUT_VALUE] != 4u || m->out_bytes[OUT_LOGITS] < 8u)
    FAIL("unexpected output sizes %zu, %zu (need float32 value [1] and logits [1,k>=2])", m->out_bytes[OUT_VALUE],
         m->out_bytes[OUT_LOGITS]);
  return m;
fail:
  aq_free(m);
  return NULL;
}

EXPORT int aq_num_classes(void* handle) {
  return handle ? (int)(((aq_model*)handle)->out_bytes[OUT_LOGITS] / 4) : -1;
}

static int copy_in(LiteRtTensorBuffer b, const float* src, size_t bytes) {
  void* dst = NULL;
  size_t have = 0;
  CK(LiteRtGetTensorBufferSize(b, &have));
  if (have < bytes) FAIL("input buffer %zu bytes < %zu", have, bytes);
  CK(LiteRtLockTensorBuffer(b, &dst, kLiteRtTensorBufferLockModeWrite));
  memcpy(dst, src, bytes);
  CK(LiteRtUnlockTensorBuffer(b));
  return 0;
fail:
  return -1;
}

static int copy_out(LiteRtTensorBuffer b, float* dst, size_t bytes) {
  void* src = NULL;
  size_t have = 0;
  CK(LiteRtGetTensorBufferSize(b, &have));
  if (have < bytes) FAIL("output buffer %zu bytes < %zu", have, bytes);
  CK(LiteRtLockTensorBuffer(b, &src, kLiteRtTensorBufferLockModeRead));
  memcpy(dst, src, bytes);
  CK(LiteRtUnlockTensorBuffer(b));
  return 0;
fail:
  return -1;
}

// image: 3*224*224 floats (NCHW); weather: 3 floats; out_value: 1 float; out_logits: n_logits floats.
EXPORT int aq_run(void* handle, const float* image, const float* weather, float* out_value, float* out_logits,
                  int n_logits) {
  aq_model* m = (aq_model*)handle;
  if (!m) FAIL("null model");
  if (!image || !weather || !out_value || !out_logits) FAIL("null data pointer");
  if ((size_t)n_logits * 4 != m->out_bytes[OUT_LOGITS]) FAIL("n_logits %d does not match the model", n_logits);
  if (copy_in(m->in[m->in_slot[IN_IMAGE]], image, m->in_bytes[IN_IMAGE])) goto fail;
  if (copy_in(m->in[m->in_slot[IN_WEATHER]], weather, m->in_bytes[IN_WEATHER])) goto fail;
  CK(LiteRtRunCompiledModel(m->compiled, 0, N_IN, m->in, N_OUT, m->out));
  if (copy_out(m->out[m->out_slot[OUT_VALUE]], out_value, m->out_bytes[OUT_VALUE])) goto fail;
  if (copy_out(m->out[m->out_slot[OUT_LOGITS]], out_logits, m->out_bytes[OUT_LOGITS])) goto fail;
  return 0;
fail:
  return -1;
}
