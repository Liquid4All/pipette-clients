package ai.liquid.pipette.fakes

import ai.liquid.pipette.CatalogBenchmark
import ai.liquid.pipette.plantypes.BenchmarkId
import ai.liquid.pipette.plantypes.DecodeThroughputBenchmark
import ai.liquid.pipette.plantypes.EndToEndLatencyBenchmark
import ai.liquid.pipette.plantypes.EvalBenchmark
import ai.liquid.pipette.plantypes.EvalId
import ai.liquid.pipette.plantypes.MaxMemoryUsageBenchmark
import ai.liquid.pipette.plantypes.NonNegativeCount
import ai.liquid.pipette.plantypes.PlanJson
import ai.liquid.pipette.plantypes.PositiveCount
import ai.liquid.pipette.plantypes.PrefillThroughputBenchmark
import ai.liquid.pipette.plantypes.VlThroughputBenchmark
import kotlinx.serialization.json.jsonObject

/**
 * Catalog benchmarks for tests, built from plan-types definitions so each is one the mirror accepts. The source JSON of a built one is its [PlanJson]
 * encoding, as [CatalogBenchmark.of] pairs it; [parse] goes through the sync's own decode instead, for a test about server bytes.
 */
object CatalogBenchmarks {
  /** The contract fixture `benchmark/vl_max_memory.json`, compact: a kind the mirror decodes and no Android engine runs. */
  const val VL_MAX_MEMORY_JSON: String =
    """{"benchmark_id":"vl_max_memory_224x336_t0_f2","benchmark_type":"vl_max_memory","parameter_image_height":336,""" +
      """"parameter_image_width":224,"parameter_num_images":2,"parameter_text_tokens":0}"""

  /** The contract fixture `benchmark/vl_spec_decode.vl-spec-decode-corpus_1.mmspec@1.git.json`, compact: the other kind with no runner here. */
  const val VL_SPEC_DECODE_JSON: String =
    """{"benchmark_id":"vl_spec_decode_mmspec_test_gqa_k8","benchmark_type":"vl_spec_decode","dataset":{"adapter":"mmspec@1","bytes":15955456,""" +
      """"digest":"1862eedc832710f6c4776472d00d5ee4aa0a16d85d6a9c433398109f90239810","format":"vl-spec-decode-corpus/1","subset":"GQA",""" +
      """"upstream":{"digest":"2bd3c7b41707c10d91726e90545b9ec5d741ac947637c90e2f9d5fe6321fa8f7",""" +
      """"identity":"2923603292c7dd463ad01a119f57965817778fc3","license":"Apache-2.0","revision":"290486861eabd746075ca776adb66175636c1fc0",""" +
      """"source":"git","subpath":"dataset/MMSpec/test","url":"github.com/killthefullmoon/MMSpec"},""" +
      """"url":"/datasets/vl_spec_decode_mmspec_test_gqa_k8"},"parameter_batch_size":1,"parameter_draft_length":8,"parameter_max_tokens":2048,""" +
      """"parameter_temperature":0.0}"""

  fun prefill(id: String, prefill: Int): CatalogBenchmark =
    CatalogBenchmark.of(PrefillThroughputBenchmark(BenchmarkId.of(id), NonNegativeCount.of(prefill.toLong())))

  fun decode(id: String, prefill: Int, decode: Int): CatalogBenchmark =
    CatalogBenchmark.of(DecodeThroughputBenchmark(BenchmarkId.of(id), NonNegativeCount.of(prefill.toLong()), PositiveCount.of(decode.toLong())))

  fun endToEnd(id: String, prefill: Int, decode: Int): CatalogBenchmark =
    CatalogBenchmark.of(EndToEndLatencyBenchmark(BenchmarkId.of(id), NonNegativeCount.of(prefill.toLong()), PositiveCount.of(decode.toLong())))

  fun maxMemory(id: String, prefill: Int): CatalogBenchmark =
    CatalogBenchmark.of(MaxMemoryUsageBenchmark(BenchmarkId.of(id), NonNegativeCount.of(prefill.toLong())))

  fun vl(id: String, width: Int, height: Int, textTokens: Int, decodeTokens: Int): CatalogBenchmark =
    CatalogBenchmark.of(
      VlThroughputBenchmark(
        BenchmarkId.of(id),
        PositiveCount.of(width.toLong()),
        PositiveCount.of(height.toLong()),
        NonNegativeCount.of(textTokens.toLong()),
        PositiveCount.of(decodeTokens.toLong()),
      )
    )

  fun eval(id: String, evalId: String, datasetName: String, maxTokens: Int): CatalogBenchmark =
    CatalogBenchmark.of(EvalBenchmark(BenchmarkId.of(id), EvalId.of(evalId), datasetName, PositiveCount.of(maxTokens.toLong())))

  /** A server entry read as the sync reads it, keeping its text; fails the test if the mirror refuses it. */
  fun parse(json: String): CatalogBenchmark {
    val decoded = CatalogBenchmark.decode(PlanJson.parseToJsonElement(json).jsonObject)
    return checkNotNull((decoded as? CatalogBenchmark.Decoded.Kept)?.benchmark) { "expected the entry to decode, got $decoded: $json" }
  }

  /** The array text a sync would store for [entries]: their source JSON joined, as the index holds them. */
  fun indexJson(entries: List<CatalogBenchmark>): String = entries.joinToString(",", prefix = "[", postfix = "]") { it.sourceJson }
}
