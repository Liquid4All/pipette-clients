package ai.liquid.pipette.plantypes

import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * The flag families' hand-written resolution and spellings: `cell/runtime_flags.rs`, `cell/benchmark_flags.rs` and `cell/model_flags.rs`, each held
 * to the outputs the crate's own tests pin, and the spec check of `cell/mod.rs`.
 */
class FlagsTest {
  /** A refusal names the axes in wire words, as a plan spells them, never as the Kotlin constants. */
  @Test
  fun aRefusalNamesItsAxesInWireWords() {
    val axes = FlagAxes(BenchmarkType.EVAL, RuntimeType.LLAMACPP_APK_PIPETTE, ModelType.GGUF_VISION)
    assertEquals("eval × llamacpp_apk_pipette × gguf_vision", axes.toString())
    val runtime =
      assertThrows(RuntimeFlagsError.NoSuchCombination::class.java) { RuntimeFlagRef(BenchmarkType.EVAL, axes.runtime, axes.model).resolve() }
    assertEquals("no runtime flags defined for eval × llamacpp_apk_pipette × gguf_vision", runtime.message)
    val benchmark =
      assertThrows(BenchmarkFlagsError.NoSuchCombination::class.java) { BenchmarkFlagRef(BenchmarkType.EVAL, axes.runtime, axes.model).resolve() }
    assertEquals("no benchmark flags defined for gguf_vision running eval on llamacpp_apk_pipette", benchmark.message)
    val model =
      assertThrows(ModelFlagsError.NoSuchCombination::class.java) { ModelFlagRef(BenchmarkType.DECODE_THROUGHPUT, ModelType.GGUF_TEXT).resolve() }
    assertEquals("no model flags defined for gguf_text on decode_throughput", model.message)
  }

  /** The crate's `deny_reasoning_effort`: a vision cell has no effort to carry, so one set there is refused by name. */
  @Test
  fun aVisionEvalRefusesAReasoningEffort() {
    val error =
      assertThrows(ModelFlagsError.KnobNotAllowed::class.java) {
        ModelFlagRef(BenchmarkType.EVAL, ModelType.GGUF_VISION, enableThinking = true, reasoningEffort = ReasoningEffort.LOW).resolve()
      }
    assertEquals("reasoning_effort is not a valid model flag for gguf_vision on eval", error.message)
    assertEquals(ModelFlags.EvalGgufVision(true), ModelFlagRef(BenchmarkType.EVAL, ModelType.GGUF_VISION, enableThinking = true).resolve())
  }

  /** A table of variants fails loudly on a key two rows share, rather than keeping the last; each table here keys every row once. */
  @Test
  fun aDuplicatedVariantKeyFailsLoudly() {
    assertThrows(IllegalStateException::class.java) { uniquelyKeyed(listOf("a", "ab", "b")) { it.first() } }
    assertEquals(mapOf('a' to "a", 'b' to "b"), uniquelyKeyed(listOf("a", "b")) { it.first() })
    assertEquals(6, RuntimeFlags.APK_VARIANTS.size)
    assertEquals(5, BenchmarkFlags.APK_VARIANTS.size)
    for ((axes, variant) in RuntimeFlags.APK_VARIANTS) assertEquals(axes, variant(null, null, null, null).axes)
    for ((axes, variant) in BenchmarkFlags.APK_VARIANTS) assertEquals(axes, variant(null, null, null).axes)
  }

  /** `canonical_string`, against the crate's cases: `enable_thinking` first, the effort in its wire word, null when nothing is set. */
  @Test
  fun theCanonicalStringIsTheCratesSpelling() {
    val cases =
      mapOf(
        ModelFlags.EvalGgufText(true) to "enable_thinking=true",
        ModelFlags.EvalGgufText(false) to "enable_thinking=false",
        ModelFlags.EvalGgufText(true, ReasoningEffort.LOW) to "enable_thinking=true,reasoning_effort=low",
        ModelFlags.EvalGgufText(false, ReasoningEffort.HIGH) to "enable_thinking=false,reasoning_effort=high",
        ModelFlags.EvalGgufText(null, ReasoningEffort.MEDIUM) to "reasoning_effort=medium",
        ModelFlags.EvalGgufVision(true) to "enable_thinking=true",
      )
    for ((flags, expected) in cases) assertEquals(expected, flags.canonicalString)
    assertNull(ModelFlags.EvalGgufText(null).canonicalString)
    assertEquals(listOf("low", "medium", "high"), ReasoningEffort.entries.map { it.wire })
  }

  /** `submission_string`: the knobs report on an eval alone, every other kind carrying nothing. */
  @Test
  fun theSubmissionStringIsReportedOnAnEvalAlone() {
    val flags = ModelFlags.EvalGgufText(true)
    for (type in BenchmarkType.entries) {
      assertEquals(
        type.wire,
        if (type == BenchmarkType.EVAL || type == BenchmarkType.VLM_EVAL) "enable_thinking=true" else null,
        flags.submissionString(type),
      )
    }
  }

  /** `submission_value`: the knobs alone, axes removed, keys sorted, as `canonicalize_flags` stores them. */
  @Test
  fun theSubmissionValueIsTheKnobsSorted() {
    val runtime = RuntimeFlags.DecodeThroughputLlamacppApkPipetteGgufText(99u, 4096u, 512u, LlamacppLoadMode.MMAP)
    assertEquals("""{"ctx_size":4096,"load_mode":"mmap","n_ubatch":512,"number_gpu_layers":99}""", runtime.submissionValue())
    assertEquals("{}", RuntimeFlags.EvalLlamacppApkPipetteGgufText(null, null, null, null).submissionValue())
    val benchmark = BenchmarkFlags.PrefillThroughputLlamacppApkPipetteGgufText(readiness = ReadinessOverrides(maxWaitSecs = 300u, skipThermal = true))
    assertEquals("""{"readiness":{"max_wait_secs":300,"skip_thermal":true}}""", benchmark.submissionValue())
    val nested =
      JsonObject(mapOf("b" to JsonArray(listOf(JsonObject(mapOf("z" to JsonPrimitive(1), "a" to JsonPrimitive(2))))), "a" to JsonPrimitive(0)))
    assertEquals("""{"a":0,"b":[{"a":2,"z":1}]}""", submissionValue(nested))
  }

  /** A ref resolves into the variant its triple names, and flattens back to the same ref. */
  @Test
  fun aRefResolvesAndFlattensBack() {
    val ref = RuntimeFlagRef(BenchmarkType.VL_THROUGHPUT, RuntimeType.LLAMACPP_APK_PIPETTE, ModelType.GGUF_VISION, ctxSize = 8192u)
    val flags = ref.resolve()
    assertTrue(flags is RuntimeFlags.VlThroughputLlamacppApkPipetteGgufVision)
    assertEquals(ref, RuntimeFlagRef(flags))
  }

  /** The crate's `ClientRunSpec::validate` checks the runtime half of the pair as well as the model half. */
  @Test
  fun aSpecsRuntimeFlagsMustBeForItsOwnRuntime() {
    val model = """{"type":"gguf_text","source":"huggingface","org":"o","repo_name":"r","path":"m.gguf"}"""
    val runtime = """{"type":"llamacpp_apk_pipette","flavor":"android-arm64-v8","repository_url":"github.com/a/b","repository_version":"b1"}"""
    fun spec(flagsRuntime: String) =
      decodePlan(
        ClientRunSpec.serializer(),
        """{"benchmark":"d","model":$model,"runtime":$runtime,
          "runtime_flags":{"benchmark_type":"decode_throughput","runtime_type":"$flagsRuntime","model_type":"gguf_text"}}""",
      )
    spec("llamacpp_apk_pipette").validate()
    val error = assertThrows(RunSpecError.RuntimeFlagsForAnotherPair::class.java) { spec("llamacpp_ios_pipette").validate() }
    assertEquals(RuntimeType.LLAMACPP_IOS_PIPETTE, error.flagsRuntime)
  }

  /** A spec is written in the crate's field order, an unset group as `null` in its own place rather than first. */
  @Test
  fun aSpecIsWrittenInTheCratesFieldOrder() {
    val model = """{"type":"gguf_text","source":"huggingface","org":"o","repo_name":"r","path":"m.gguf"}"""
    val runtime = """{"type":"llamacpp_apk_pipette","flavor":"android-arm64-v8","repository_url":"github.com/a/b","repository_version":"b1"}"""
    val flags = """{"benchmark_type":"eval","model_type":"gguf_text","enable_thinking":true}"""
    val spec = decodePlan(ClientRunSpec.serializer(), """{"benchmark":"e","model":$model,"runtime":$runtime,"model_flags":$flags}""")
    val written = PlanJson.encodeToJsonElement(ClientRunSpec.serializer(), spec) as JsonObject
    assertEquals(listOf("benchmark", "model", "runtime", "runtime_flags", "model_flags", "benchmark_flags"), written.keys.toList())
  }
}
