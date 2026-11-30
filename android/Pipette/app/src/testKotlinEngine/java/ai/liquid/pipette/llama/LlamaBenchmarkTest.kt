package ai.liquid.pipette.llama

import ai.liquid.pipette.BenchmarkCooldownCallback
import ai.liquid.pipette.BenchmarkProgressCallback
import ai.liquid.pipette.BenchmarkThermalCallback
import ai.liquid.pipette.ReadinessOutcome
import ai.liquid.pipette.plantypes.BatchSize
import ai.liquid.pipette.plantypes.BenchmarkType
import ai.liquid.pipette.plantypes.DEFAULT_NUM_IMAGES
import ai.liquid.pipette.plantypes.DecodeThroughputBenchmark
import ai.liquid.pipette.plantypes.EvalBenchmark
import ai.liquid.pipette.plantypes.EvalSample
import ai.liquid.pipette.plantypes.PrefillThroughputBenchmark
import ai.liquid.pipette.plantypes.VlThroughputBenchmark
import ai.liquid.pipette.thermal.AndroidThermalStatus
import java.util.concurrent.CancellationException
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test

class LlamaBenchmarkTest {

  /**
   * Every field the engine reads, decoded through the mirror into its kind. The prefill entry carries the other kinds' fields too, as the old test's
   * did: the mirror ignores what its kind does not model, as the crate does, and gives the kind's default for what it omits.
   */
  @Test
  fun decodeDefinitionExtractsAllFields() {
    val prefill =
      LlamaBenchmark.decodeDefinition(
        """
        {
          "benchmark_id": "prefill_throughput_512",
          "benchmark_type": "prefill_throughput",
          "parameter_prefill_tokens": 512,
          "parameter_decode_tokens": 128,
          "parameter_max_tokens": 256,
          "parameter_mcq_choices": ["A", "B", "C"],
          "parameter_image_width": 224,
          "parameter_image_height": 224,
          "parameter_text_tokens": 64,
          "parameter_num_images": 1
        }
        """
          .trimIndent()
      )
    assertTrue(prefill is PrefillThroughputBenchmark)
    prefill as PrefillThroughputBenchmark
    assertEquals("prefill_throughput_512", prefill.benchmarkId.value)
    assertEquals(BenchmarkType.PREFILL_THROUGHPUT, prefill.benchmarkType)
    assertEquals(512, prefill.parameterPrefillTokens.value)
    assertEquals(BatchSize.ONE, prefill.parameterBatchSize)

    val decode = LlamaBenchmark.decodeDefinition(decodeThroughputJson("decode_512_128", prefill = 512, decode = 128)) as DecodeThroughputBenchmark
    assertEquals(512, decode.parameterPrefillTokens.value)
    assertEquals(128, decode.parameterDecodeTokens.value)

    val eval =
      LlamaBenchmark.decodeDefinition(
        """
        {
          "benchmark_id": "eval_gpqa_diamond",
          "benchmark_type": "eval",
          "parameter_eval_id": "gpqa_diamond",
          "parameter_dataset_name": "gpqa",
          "parameter_max_tokens": 256,
          "parameter_mcq_choices": ["A", "B", "C"],
          "samples": [{"id": "row-1#0", "messages": [{"role": "user", "content": "2 + 2?"}]}]
        }
        """
          .trimIndent()
      ) as EvalBenchmark
    assertEquals(256, eval.parameterMaxTokens.value)
    assertEquals(listOf("A", "B", "C"), eval.parameterMcqChoices)
    assertEquals(listOf(EvalSample("row-1#0", listOf(mapOf("role" to "user", "content" to "2 + 2?")))), eval.samples)

    val vl = LlamaBenchmark.decodeDefinition(vlThroughputJson(numImages = 1)) as VlThroughputBenchmark
    assertEquals(224, vl.parameterImageWidth.value)
    assertEquals(224, vl.parameterImageHeight.value)
    assertEquals(64, vl.parameterTextTokens.value)
    assertEquals(1, vl.parameterNumImages.value)

    // An omitted image count is the crate's `default_num_images`, one.
    assertEquals(
      DEFAULT_NUM_IMAGES,
      (LlamaBenchmark.decodeDefinition(vlThroughputJson(numImages = null)) as VlThroughputBenchmark).parameterNumImages,
    )
  }

  @Test
  fun requiredCtxSizeComputesBoundsPerType() {
    val prefillDef =
      LlamaBenchmark.decodeDefinition("""{"benchmark_id": "prefill_512", "benchmark_type": "prefill_throughput", "parameter_prefill_tokens": 512}""")
    assertEquals(512, LlamaBenchmark.requiredCtxSize(prefillDef)?.toInt())

    val decodeDef = LlamaBenchmark.decodeDefinition(decodeThroughputJson("decode_512_128", prefill = 512, decode = 128))
    assertEquals(640, LlamaBenchmark.requiredCtxSize(decodeDef)?.toInt())

    val e2eDef =
      LlamaBenchmark.decodeDefinition(
        """{"benchmark_id": "e2e_512_128", "benchmark_type": "end_to_end_latency", "parameter_prefill_tokens": 512, "parameter_decode_tokens": 128}"""
      )
    assertEquals(640, LlamaBenchmark.requiredCtxSize(e2eDef)?.toInt())

    val maxMemDef =
      LlamaBenchmark.decodeDefinition("""{"benchmark_id": "max_mem_512", "benchmark_type": "max_memory_usage", "parameter_prefill_tokens": 512}""")
    assertEquals(513, LlamaBenchmark.requiredCtxSize(maxMemDef)?.toInt())

    val vlDef =
      LlamaBenchmark.decodeDefinition(
        """
        {
          "benchmark_id": "vl_throughput",
          "benchmark_type": "vl_throughput",
          "parameter_image_width": 224,
          "parameter_image_height": 224,
          "parameter_text_tokens": 50,
          "parameter_decode_tokens": 32
        }
        """
          .trimIndent()
      )
    // 224 / 14 = 16 patches per dimension. 16 * 16 = 256 image tokens + 50 text + 32 decode = 338.
    assertEquals(338, LlamaBenchmark.requiredCtxSize(vlDef)?.toInt())

    val evalDef =
      LlamaBenchmark.decodeDefinition(
        """{"benchmark_id": "eval", "benchmark_type": "eval", "parameter_eval_id": "ifbench", """ +
          """"parameter_dataset_name": "ifbench", "parameter_max_tokens": 128}"""
      )
    assertEquals(LlamaBenchmark.EVAL_PROMPT_BUDGET + 128, LlamaBenchmark.requiredCtxSize(evalDef)?.toInt())

    // Legal counts can sum past Int.MAX_VALUE; the bound must saturate (refusing every context), not wrap negative and admit one.
    val hugeDef = LlamaBenchmark.decodeDefinition(decodeThroughputJson("decode_max", prefill = Int.MAX_VALUE, decode = 1))
    assertEquals(Int.MAX_VALUE + 1L, LlamaBenchmark.requiredCtxSize(hugeDef))
    assertThrows(IllegalStateException::class.java) { LlamaBenchmark.checkCtxSize(hugeDef, Int.MAX_VALUE) }
  }

  @Test
  fun checkCtxSizeThrowsWhenContextTooSmall() {
    val def = LlamaBenchmark.decodeDefinition(decodeThroughputJson("decode_512_128", prefill = 512, decode = 128))

    // Passes when contextSize >= 640.
    LlamaBenchmark.checkCtxSize(def, 1024)
    LlamaBenchmark.checkCtxSize(def, 640)

    // Fails when contextSize < 640, worded as before (and as android/native/benchmarks.rs words it).
    val ex = assertThrows(IllegalStateException::class.java) { LlamaBenchmark.checkCtxSize(def, 512) }
    assertEquals(
      "context_size 512 is too small for benchmark 'decode_512_128' (needs at least 640; prefill=512, decode=128, max_tokens=256). " +
        "Increase Context Size in the Job settings.",
      ex.message,
    )
  }

  @Test
  fun readinessGateHandlesNullAndReadyCleanly() {
    // Null callback is no-op.
    LlamaBenchmark.readinessGate(null)

    // Ready (null return) is no-op.
    val readyCooldown = BenchmarkCooldownCallback { null }
    LlamaBenchmark.readinessGate(readyCooldown)
  }

  @Test
  fun readinessGateThrowsCancellationOnCancelPrefix() {
    val cancelCooldown = BenchmarkCooldownCallback { "${ReadinessOutcome.CANCELLED_PREFIX}user tapped cancel" }
    assertThrows(CancellationException::class.java) { LlamaBenchmark.readinessGate(cancelCooldown) }
  }

  @Test
  fun readinessGateThrowsOnTimeoutPrefix() {
    val timeoutCooldown = BenchmarkCooldownCallback { "${ReadinessOutcome.TIMED_OUT_PREFIX}headroom 0.98 status moderate" }
    val ex = assertThrows(IllegalStateException::class.java) { LlamaBenchmark.readinessGate(timeoutCooldown) }
    assertTrue(ex.message!!.contains("device failed to cool within the time budget: last seen headroom 0.98 status moderate"))
  }

  @Test
  fun sampleThermalParsesHeadroomAndStatus() {
    val validCallback =
      object : BenchmarkThermalCallback {
        override fun sampleHeadroom(): Float = 0.45f

        override fun sampleStatus(): Int = 0 // NONE
      }

    val reading = LlamaBenchmark.sampleThermal(validCallback)
    assertNotNull(reading)
    assertEquals(0.45f, reading!!.androidThermalHeadroom)
    assertEquals(AndroidThermalStatus.NONE, reading.androidThermalStatus)

    val nanCallback =
      object : BenchmarkThermalCallback {
        override fun sampleHeadroom(): Float = Float.NaN

        override fun sampleStatus(): Int = 99 // out of bounds
      }

    val nanReading = LlamaBenchmark.sampleThermal(nanCallback)
    assertNotNull(nanReading)
    assertNull(nanReading!!.androidThermalHeadroom)
    assertNull(nanReading.androidThermalStatus)
  }

  @Test
  fun mergeThermalPopulatesJsonWhenComplete() {
    val result = JSONObject()
    val before =
      listOf(LlamaBenchmark.ThermalReading(0.3f, AndroidThermalStatus.NONE), LlamaBenchmark.ThermalReading(0.35f, AndroidThermalStatus.NONE))
    val after =
      listOf(LlamaBenchmark.ThermalReading(0.32f, AndroidThermalStatus.NONE), LlamaBenchmark.ThermalReading(0.38f, AndroidThermalStatus.NONE))

    LlamaBenchmark.mergeThermal(result, before, after)

    assertTrue(result.has("device_android_thermal_headroom_before"))
    assertTrue(result.has("device_android_thermal_headroom_after"))
    assertTrue(result.has("device_android_thermal_status_before"))
    assertTrue(result.has("device_android_thermal_status_after"))

    val hrBefore = result.getJSONArray("device_android_thermal_headroom_before")
    assertEquals(2, hrBefore.length())
    assertEquals(0.3, hrBefore.getDouble(0), 1e-4)

    val stAfter = result.getJSONArray("device_android_thermal_status_after")
    assertEquals("none", stAfter.getString(0))
  }

  @Test
  fun mergeThermalOmitsIncompleteTelemetry() {
    val result = JSONObject()
    val beforeWithNullHeadroom =
      listOf(LlamaBenchmark.ThermalReading(0.3f, AndroidThermalStatus.NONE), LlamaBenchmark.ThermalReading(null, AndroidThermalStatus.NONE))
    val after =
      listOf(LlamaBenchmark.ThermalReading(0.32f, AndroidThermalStatus.NONE), LlamaBenchmark.ThermalReading(0.38f, AndroidThermalStatus.NONE))

    LlamaBenchmark.mergeThermal(result, beforeWithNullHeadroom, after)

    // before headroom had a null sample, so all-or-nothing scalar series omits it.
    assertTrue(!result.has("device_android_thermal_headroom_before"))
    // after headroom was complete.
    assertTrue(result.has("device_android_thermal_headroom_after"))
    // status was complete on both.
    assertTrue(result.has("device_android_thermal_status_before"))
    assertTrue(result.has("device_android_thermal_status_after"))
  }

  @Test
  fun reportMeasurementThrowsOnCancellation() {
    val cancellingProgress = BenchmarkProgressCallback { _, _, _ -> false }
    assertThrows(CancellationException::class.java) { LlamaBenchmark.reportMeasurement(cancellingProgress, 0, 5) }

    val continuingProgress = BenchmarkProgressCallback { _, _, _ -> true }
    LlamaBenchmark.reportMeasurement(continuingProgress, 0, 5)
  }
}

internal fun decodeThroughputJson(id: String, prefill: Int, decode: Int): String =
  """{"benchmark_id": "$id", "benchmark_type": "decode_throughput", "parameter_prefill_tokens": $prefill, "parameter_decode_tokens": $decode}"""

internal fun vlThroughputJson(numImages: Int?): String {
  val images = numImages?.let { """, "parameter_num_images": $it""" } ?: ""
  return """{"benchmark_id": "vl_throughput_224", "benchmark_type": "vl_throughput", "parameter_image_width": 224, """ +
    """"parameter_image_height": 224, "parameter_text_tokens": 64, "parameter_decode_tokens": 32$images}"""
}
