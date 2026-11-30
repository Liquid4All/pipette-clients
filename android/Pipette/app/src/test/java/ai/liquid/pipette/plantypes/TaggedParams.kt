package ai.liquid.pipette.plantypes

import kotlinx.serialization.SerializationException
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.jsonObject

/**
 * The crate's tagged `BenchmarkParams`, read as the server reads a declared pair: `benchmark_type` beside the kind's fields in one object. The port
 * of `ContractTests.swift`'s `TaggedParams`. This client only writes the pair, so the reader lives with the test.
 *
 * Every field but an eval's optional ones is required, as the crate's serde requires it: each kind's fields are read by its own serializer, which
 * declares no defaults.
 */
object TaggedParams {
  private const val TAG = "benchmark_type"

  /** `json` read through [decodePlan], as every plan-types body is, so it is held to the same JSON rules and refusals as the app's reads. */
  fun read(json: String): BenchmarkParams {
    val obj = decodePlan(JsonObject.serializer(), json)
    val tag = (obj[TAG] as? JsonPrimitive)?.takeIf { it.isString } ?: throw SerializationException("no string $TAG")
    val fields = JsonObject(obj - TAG)
    return when (decodePlan(BenchmarkType.serializer(), tag)) {
      BenchmarkType.PREFILL_THROUGHPUT -> decodePlan(BenchmarkParams.PrefillThroughput.serializer(), fields)
      BenchmarkType.DECODE_THROUGHPUT -> decodePlan(BenchmarkParams.DecodeThroughput.serializer(), fields)
      BenchmarkType.END_TO_END_LATENCY -> decodePlan(BenchmarkParams.EndToEndLatency.serializer(), fields)
      BenchmarkType.MAX_MEMORY_USAGE -> decodePlan(BenchmarkParams.MaxMemoryUsage.serializer(), fields)
      BenchmarkType.EVAL -> decodePlan(BenchmarkParams.Eval.serializer(), fields)
      BenchmarkType.VLM_EVAL -> decodePlan(BenchmarkParams.VlmEval.serializer(), fields)
      BenchmarkType.VL_THROUGHPUT -> decodePlan(BenchmarkParams.VlThroughput.serializer(), fields)
      BenchmarkType.VL_MAX_MEMORY -> decodePlan(BenchmarkParams.VlMaxMemory.serializer(), fields)
      BenchmarkType.VL_SPEC_DECODE -> decodePlan(BenchmarkParams.VlSpecDecode.serializer(), fields)
    }
  }

  /** `params` as a submission writes it: the untagged fields, with `benchmark_type` beside them. */
  fun declared(params: BenchmarkParams): JsonObject {
    val fields = PlanJson.encodeToJsonElement(BenchmarkParams.Serializer, params).jsonObject
    return JsonObject(fields + (TAG to JsonPrimitive(params.benchmarkType.wire)))
  }
}
