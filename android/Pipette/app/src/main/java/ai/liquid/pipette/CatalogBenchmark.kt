package ai.liquid.pipette

import ai.liquid.pipette.plantypes.BenchmarkDefinition
import ai.liquid.pipette.plantypes.BenchmarkId
import ai.liquid.pipette.plantypes.BenchmarkType
import ai.liquid.pipette.plantypes.DecodeThroughputBenchmark
import ai.liquid.pipette.plantypes.EndToEndLatencyBenchmark
import ai.liquid.pipette.plantypes.EvalBenchmark
import ai.liquid.pipette.plantypes.MaxMemoryUsageBenchmark
import ai.liquid.pipette.plantypes.NonNegativeCount
import ai.liquid.pipette.plantypes.PlanJson
import ai.liquid.pipette.plantypes.PositiveCount
import ai.liquid.pipette.plantypes.PrefillThroughputBenchmark
import ai.liquid.pipette.plantypes.VlMaxMemoryBenchmark
import ai.liquid.pipette.plantypes.VlSpecDecodeBenchmark
import ai.liquid.pipette.plantypes.VlThroughputBenchmark
import ai.liquid.pipette.plantypes.VlmEvalBenchmark
import ai.liquid.pipette.plantypes.decodePlan
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive

/**
 * One benchmark of the synced catalog: the plan-types [definition] the app reads its fields from, paired with [sourceJson], the entry as the server
 * sent it.
 *
 * The two travel together because they have different jobs. The definition is the check and the typed view: an entry the mirror refuses never becomes
 * one of these. The source text is what is stored and what the engine is handed, so a field the mirror does not model (or models with a default the
 * engine reads differently) still reaches the run exactly as the server wrote it. Re-encoding the definition instead would be the lossy round trip
 * this type exists to avoid.
 *
 * Built by [decode] (a synced entry) or [of] (a definition this client constructed, whose source is then its [PlanJson] encoding).
 */
class CatalogBenchmark private constructor(val definition: BenchmarkDefinition, val sourceJson: String) {
  val benchmarkId: BenchmarkId
    get() = definition.benchmarkId

  val type: BenchmarkType
    get() = definition.benchmarkType

  /** The `benchmark_type` wire tag, the spelling a job manifest stores in `JobCell.benchmarkType`. */
  val benchmarkType: String
    get() = type.wire

  /** Short human label for the parameters, used in the picker, search and job filters. */
  val label: String
    get() =
      when (val d = definition) {
        is PrefillThroughputBenchmark -> "${d.parameterPrefillTokens}tok in${batchSuffix(d.parameterBatchSize.value)}"
        is DecodeThroughputBenchmark ->
          "${d.parameterPrefillTokens}tok in - ${d.parameterDecodeTokens} tok out${batchSuffix(d.parameterBatchSize.value)}"
        is EndToEndLatencyBenchmark ->
          "${d.parameterPrefillTokens}tok in - ${d.parameterDecodeTokens} tok out${batchSuffix(d.parameterBatchSize.value)}"
        is MaxMemoryUsageBenchmark -> "${d.parameterPrefillTokens}tok context"
        is VlThroughputBenchmark ->
          "${d.parameterImageWidth}x${d.parameterImageHeight} - ${d.parameterTextTokens}tok text - ${d.parameterDecodeTokens} tok out"
        is EvalBenchmark,
        is VlmEvalBenchmark,
        is VlMaxMemoryBenchmark,
        is VlSpecDecodeBenchmark -> benchmarkId.value
      }

  override fun equals(other: Any?): Boolean = other is CatalogBenchmark && definition == other.definition && sourceJson == other.sourceJson

  override fun hashCode(): Int = 31 * definition.hashCode() + sourceJson.hashCode()

  override fun toString(): String = "CatalogBenchmark($benchmarkId, $benchmarkType)"

  /**
   * The outcome of reading one server catalog entry, split so the sync can apply the tolerance policy PIP-248 specifies: an unrecognized type is
   * skipped quietly, a known type the mirror refuses is skipped and reported as an error.
   */
  sealed interface Decoded {
    data class Kept(val benchmark: CatalogBenchmark) : Decoded

    /**
     * `benchmark_type` is absent or names no type the mirror knows. Quiet on purpose: a newer server catalog reaching an older client is expected,
     * not a fault, and logging it as one trains readers to ignore the log.
     */
    data class UnknownType(val benchmarkId: String, val type: String) : Decoded

    /**
     * A type the mirror knows, carrying something it refuses: a missing or ill-typed parameter, an id outside the crate's grammar, a count out of
     * range. Worth an error: server and client disagree about a shape both implement, which is a bug on one side rather than a version skew.
     */
    data class Refused(val benchmarkId: String, val type: String, val detail: String) : Decoded
  }

  /** The picker shows two rows at different concurrency apart; the reference size adds nothing to a label that predates it. */
  private fun batchSuffix(batchSize: Int): String = if (batchSize == 1) "" else " x$batchSize in flight"

  companion object {
    /** A definition this client built rather than received, paired with its [PlanJson] encoding: there are no server bytes to keep. */
    fun of(definition: BenchmarkDefinition): CatalogBenchmark =
      CatalogBenchmark(definition, PlanJson.encodeToString(BenchmarkDefinition.serializer(), definition))

    /**
     * Read one catalog entry with the mirror, keeping the entry's own text as [sourceJson].
     *
     * The type is classified before the decode, by membership of the `benchmark_type` tag in [BenchmarkType], so the split between
     * [Decoded.UnknownType] and [Decoded.Refused] does not depend on the wording of the serializer's unknown-subclass error. A bad id on a known type
     * is therefore a refusal, not an unknown type.
     *
     * The source text is the parsed element printed back compactly, which is the server's bytes for a compact body like serde's: key order, number
     * spellings and string contents (a `/` included) survive, where org.json's re-serialization reordered keys and escaped `/` as `\/`. Only
     * insignificant whitespace and the spelling of an escape such as `é` are normalized.
     */
    fun decode(element: JsonObject): Decoded {
      val rawId = (element["benchmark_id"] as? JsonPrimitive)?.takeIf { it.isString }?.content?.ifEmpty { null } ?: "<no id>"
      val rawType = (element["benchmark_type"] as? JsonPrimitive)?.takeIf { it.isString }?.content
      if (rawType == null || benchmarkTypeOrNull(rawType) == null) return Decoded.UnknownType(rawId, rawType ?: "nil")
      return try {
        Decoded.Kept(CatalogBenchmark(decodePlan(BenchmarkDefinition.serializer(), element), element.toString()))
      } catch (error: IllegalArgumentException) {
        // SerializationException (every decode refusal, ModelError included via decodeChecked) is an IllegalArgumentException.
        Decoded.Refused(rawId, rawType, error.message ?: error.javaClass.simpleName)
      }
    }

    /** [decode] for an element that may not be an object; a non-object entry decodes to nothing. */
    fun decodeOrNull(element: JsonElement): CatalogBenchmark? = ((element as? JsonObject)?.let(::decode) as? Decoded.Kept)?.benchmark

    /**
     * Reconstruct a benchmark from a structured id, for the four ladder types: the resolution fallback when the synced catalog has no entry for an id
     * (a historical job whose benchmark left the catalog, or before the first sync). Mirrors iOS `BenchmarkDefinition(parsingId:)` and the Rust
     * `BenchmarkType::from_id`: the type is the matched prefix and the workload numbers are parsed straight out of the id.
     * - `prefill_throughput_<P>` -> [PrefillThroughputBenchmark]
     * - `max_memory_usage_<P>` -> [MaxMemoryUsageBenchmark]
     * - `decode_throughput_<P>_<D>` -> [DecodeThroughputBenchmark]
     * - `end_to_end_latency_<P>_<D>` -> [EndToEndLatencyBenchmark]
     *
     * The rebuilt definition is checked as a synced one is (an id in the crate's grammar, counts in range, a decode count of at least one) and its
     * source is its [PlanJson] encoding, the only JSON there is for it. Null for `eval`, the VL kinds, `_smoke`, a `_bs<n>` id, or anything that does
     * not match a ladder type with the expected trailing integers.
     */
    fun parseId(id: String): CatalogBenchmark? {
      if (!BenchmarkId.validate(id)) return null
      val bid = BenchmarkId.of(id)
      // (type prefix, arity, builder over the trailing integers). First match whose id has exactly `arity` integer segments wins.
      val ladder =
        listOf<Triple<String, Int, (List<Long>) -> BenchmarkDefinition>>(
          Triple("prefill_throughput", 1) { PrefillThroughputBenchmark(bid, NonNegativeCount.of(it[0])) },
          Triple("max_memory_usage", 1) { MaxMemoryUsageBenchmark(bid, NonNegativeCount.of(it[0])) },
          Triple("decode_throughput", 2) { DecodeThroughputBenchmark(bid, NonNegativeCount.of(it[0]), PositiveCount.of(it[1])) },
          Triple("end_to_end_latency", 2) { EndToEndLatencyBenchmark(bid, NonNegativeCount.of(it[0]), PositiveCount.of(it[1])) },
        )
      return ladder.firstNotNullOfOrNull { (type, arity, build) ->
        suffixInts(id, type)?.takeIf { it.size == arity }?.let { nums -> runCatching { of(build(nums)) }.getOrNull() }
      }
    }

    /** The trailing integers after `<type>_` in [id], or null if the prefix doesn't match or any segment isn't an integer. */
    private fun suffixInts(id: String, type: String): List<Long>? {
      val prefix = "${type}_"
      if (!id.startsWith(prefix)) return null
      val parts = id.removePrefix(prefix).split("_")
      val nums = parts.mapNotNull { it.toLongOrNull() }
      return if (parts.isNotEmpty() && nums.size == parts.size) nums else null
    }
  }
}

/**
 * The [BenchmarkType] a stored `benchmark_type` string names, or null: an exact match on the `snake_case` wire spelling, as a job manifest writes it.
 * Not [BenchmarkType.parse], which also takes `kebab-case` and throws.
 */
fun benchmarkTypeOrNull(wire: String): BenchmarkType? = BenchmarkType.entries.firstOrNull { it.wire == wire }

/**
 * Whether this benchmark must observe the model load itself, so the runner has to load fresh inside the measured window rather than reuse a resident
 * handle: the memory kinds, whose whole measurement is the peak the load produces, and `vl_spec_decode`, as iOS `BenchmarkType.requiresFreshLoad`
 * answers. Only `max_memory_usage` of these runs on Android today.
 *
 * Lives on the type, because a call site that restates the rule is free to restate it wrongly: this began as `cell.benchmarkType ==
 * MAX_MEMORY_USAGE.wire` in [JobRunner], which compares a nullable wire string and quietly answered false for a cell whose manifest predates the
 * stored type.
 */
val BenchmarkType.requiresFreshLoad: Boolean
  get() =
    when (this) {
      BenchmarkType.MAX_MEMORY_USAGE,
      BenchmarkType.VL_MAX_MEMORY,
      BenchmarkType.VL_SPEC_DECODE -> true
      BenchmarkType.PREFILL_THROUGHPUT,
      BenchmarkType.DECODE_THROUGHPUT,
      BenchmarkType.END_TO_END_LATENCY,
      BenchmarkType.EVAL,
      BenchmarkType.VL_THROUGHPUT,
      BenchmarkType.VLM_EVAL -> false
    }

/**
 * Whether a cell of this type needs an mmproj paired with its model, so [JobRunner.planCells] can decide which benchmarks get the vision-pairing loop
 * (mmproj selection, `isVlCompatible` gating) instead of the plain one. Lives on the type for the same reason [requiresFreshLoad] does: a call site
 * that restates `== VL_THROUGHPUT` silently misses the next vision benchmark added, as [BenchmarkType.VLM_EVAL] would have if this weren't
 * centralized.
 */
val BenchmarkType.requiresVisionProjector: Boolean
  get() =
    when (this) {
      BenchmarkType.VL_THROUGHPUT,
      BenchmarkType.VL_MAX_MEMORY,
      BenchmarkType.VL_SPEC_DECODE,
      BenchmarkType.VLM_EVAL -> true
      BenchmarkType.PREFILL_THROUGHPUT,
      BenchmarkType.DECODE_THROUGHPUT,
      BenchmarkType.END_TO_END_LATENCY,
      BenchmarkType.MAX_MEMORY_USAGE,
      BenchmarkType.EVAL -> false
    }
