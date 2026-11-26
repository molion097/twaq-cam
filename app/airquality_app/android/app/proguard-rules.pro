# LiteRT 2.3.2 (com.google.ai.edge.litert:litert) is added WITHOUT its transitive litert-api: the app uses only the
# native library the AAR carries, through dart:ffi (app/native/aq_litert.c). The AAR's Java classes reference
# litert-api classes that are not on the classpath; nothing calls them and R8 removes them.
-dontwarn org.tensorflow.lite.**
-dontwarn com.google.ai.edge.litert.**
