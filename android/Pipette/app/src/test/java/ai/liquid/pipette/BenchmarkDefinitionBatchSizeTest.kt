package ai.liquid.pipette

import ai.liquid.pipette.fakes.CatalogBenchmarks
import ai.liquid.pipette.plantypes.BatchSize
import ai.liquid.pipette.plantypes.EndToEndLatencyBenchmark
import ai.liquid.pipette.plantypes.PlanJson
import kotlinx.serialization.json.jsonObject
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * `parameter_batch_size` through the catalog. The entry is decoded with the plan-types mirror and the engine is fed [CatalogBenchmark.sourceJson],
 * the entry as the server sent it, so the count the id promises reaches the run without depending on the app modelling the field.
 */
class BenchmarkDefinitionBatchSizeTest {

  /** The batched form decodes with its count, and the engine JSON carries it. */
  @Test
  fun aBatchedCatalogEntryReachesTheEngineJsonWithItsBatchSize() {
    val e2e =
      CatalogBenchmarks.parse(
        """{"benchmark_id":"end_to_end_latency_512_256_bs4","benchmark_type":"end_to_end_latency",
           "parameter_prefill_tokens":512,"parameter_decode_tokens":256,"parameter_batch_size":4}"""
      )
    val typed = e2e.definition as EndToEndLatencyBenchmark
    assertEquals(512, typed.parameterPrefillTokens.value)
    assertEquals(256, typed.parameterDecodeTokens.value)
    assertEquals(BatchSize.of(4), typed.parameterBatchSize)
    assertEquals(4, engineBatchSize(e2e))
    assertTrue(e2e.label.contains("x4 in flight"))

    val prefill =
      CatalogBenchmarks.parse(
        """{"benchmark_id":"prefill_throughput_512_bs2","benchmark_type":"prefill_throughput",
           "parameter_prefill_tokens":512,"parameter_batch_size":2}"""
      )
    assertEquals(2, engineBatchSize(prefill))
    val decode =
      CatalogBenchmarks.parse(
        """{"benchmark_id":"decode_throughput_512_100_bs8","benchmark_type":"decode_throughput",
           "parameter_prefill_tokens":512,"parameter_decode_tokens":100,"parameter_batch_size":8}"""
      )
    assertEquals(8, engineBatchSize(decode))
  }

  /**
   * An entry that omits the field means the reference procedure, as the crate's `default_batch_size` reads it. The engine is handed the entry as
   * sent, so the key stays absent there, which both engines read as `1`. A kind that carries no batch has none to read.
   */
  @Test
  fun anAbsentBatchSizeMeansOne() {
    val absent =
      CatalogBenchmarks.parse(
        """{"benchmark_id":"decode_throughput_512_100","benchmark_type":"decode_throughput",
           "parameter_prefill_tokens":512,"parameter_decode_tokens":100}"""
      )
    assertEquals(BatchSize.ONE, absent.definition.batchSize)
    assertNull(engineBatchSize(absent))
    assertFalse(absent.label.contains("in flight"))

    val peak =
      CatalogBenchmarks.parse("""{"benchmark_id":"max_memory_usage_512","benchmark_type":"max_memory_usage","parameter_prefill_tokens":512}""")
    assertNull(peak.definition.batchSize)
    assertNull(engineBatchSize(peak))
  }

  /** A null or a zero batch is refused, as the crate refuses it, rather than run as `1` and filed under an id that promises otherwise. */
  @Test
  fun aNullOrZeroBatchSizeIsRefused() {
    listOf("null", "0").forEach { value ->
      val entry =
        """{"benchmark_id":"prefill_throughput_512","benchmark_type":"prefill_throughput","parameter_prefill_tokens":512,""" +
          """"parameter_batch_size":$value}"""
      val decoded = CatalogBenchmark.decode(PlanJson.parseToJsonElement(entry).jsonObject)
      assertTrue("batch $value must be refused, got $decoded", decoded is CatalogBenchmark.Decoded.Refused)
    }
  }

  private fun engineBatchSize(benchmark: CatalogBenchmark): Int? =
    JSONObject(benchmark.sourceJson).let { if (it.has("parameter_batch_size")) it.getInt("parameter_batch_size") else null }
}
