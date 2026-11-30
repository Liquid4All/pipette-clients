package ai.liquid.pipette.llama

import ai.liquid.pipette.LlamacppLoadMode
import ai.liquid.pipette.plantypes.VlThroughputBenchmark
import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test

/** The definitions this engine refuses to run, read through the plan-types mirror before any weights are loaded. */
class LlamaBenchmarkRefusalTest {

  /**
   * A definition the mirror refuses fails the run, by name, before any weights are read: an unknown type, a count the crate refuses (the old reader
   * took `-5` and ran it), an eval missing what the crate requires, and text that is no JSON at all.
   */
  @Test
  fun aRefusedDefinitionFailsTheRunWithItsReason() {
    val refused =
      mapOf(
        """{"benchmark_id": "future_kind_1", "benchmark_type": "future_kind", "parameter_prefill_tokens": 1}""" to "unknown variant",
        """{"benchmark_id": "prefill_throughput_neg", "benchmark_type": "prefill_throughput", "parameter_prefill_tokens": -5}""" to "-5",
        decodeThroughputJson("decode_512_0", prefill = 512, decode = 0) to "got 0",
        """{"benchmark_id": "eval", "benchmark_type": "eval", "parameter_max_tokens": 16}""" to "parameter_eval_id",
        """{"benchmark_id": "prefill_throughput_512", """ to "",
      )
    for ((json, reason) in refused) {
      val ex = assertThrows(IllegalStateException::class.java) { LlamaBenchmark.decodeDefinition(json) }
      assertTrue(ex.message, ex.message!!.startsWith("invalid benchmark definition: "))
      assertTrue(ex.message, ex.message!!.contains(reason))
    }

    // runFresh decodes first, so the refusal surfaces from the run itself, before the model path is touched.
    val ex =
      assertThrows(IllegalStateException::class.java) {
        LlamaBenchmark.runFresh(
          benchmarkJson = """{"benchmark_id": "prefill_throughput_neg", "benchmark_type": "prefill_throughput", "parameter_prefill_tokens": -5}""",
          modelPath = "/nonexistent.gguf",
          nGpuLayers = 0,
          contextSize = 512,
          nUbatch = 128,
          loadMode = LlamacppLoadMode.READ,
          mmprojPath = null,
          progress = null,
          cooldown = null,
          thermal = null,
        )
      }
    assertTrue(ex.message, ex.message!!.startsWith("invalid benchmark definition: "))
  }

  /** The native (mtmd) path feeds one bitmap: more than one image is refused by name; zero runs as one, as it always has. */
  @Test
  fun aMultiImageVlCellIsRefused() {
    val ex =
      assertThrows(IllegalStateException::class.java) {
        LlamaBenchmark.checkVlNumImages(LlamaBenchmark.decodeDefinition(vlThroughputJson(numImages = 2)) as VlThroughputBenchmark)
      }
    assertEquals("vl_throughput num_images=2 not supported on the native (mtmd) path yet; only single-image cells run on-device", ex.message)
    assertEquals(1, LlamaBenchmark.checkVlNumImages(LlamaBenchmark.decodeDefinition(vlThroughputJson(numImages = 0)) as VlThroughputBenchmark))
    assertEquals(1, LlamaBenchmark.checkVlNumImages(LlamaBenchmark.decodeDefinition(vlThroughputJson(numImages = null)) as VlThroughputBenchmark))
  }
}
