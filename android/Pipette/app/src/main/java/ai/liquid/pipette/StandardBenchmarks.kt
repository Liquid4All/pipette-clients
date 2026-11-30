package ai.liquid.pipette

import ai.liquid.pipette.plantypes.BenchmarkDefinition
import ai.liquid.pipette.plantypes.BenchmarkId
import ai.liquid.pipette.plantypes.BenchmarkType
import ai.liquid.pipette.plantypes.ChatMessage
import ai.liquid.pipette.plantypes.ChatRole
import ai.liquid.pipette.plantypes.ContentPart
import ai.liquid.pipette.plantypes.DecodeThroughputBenchmark
import ai.liquid.pipette.plantypes.EndToEndLatencyBenchmark
import ai.liquid.pipette.plantypes.EvalBenchmark
import ai.liquid.pipette.plantypes.EvalId
import ai.liquid.pipette.plantypes.EvalSample
import ai.liquid.pipette.plantypes.ImageUrl
import ai.liquid.pipette.plantypes.MaxMemoryUsageBenchmark
import ai.liquid.pipette.plantypes.MessageContent
import ai.liquid.pipette.plantypes.NonNegativeCount
import ai.liquid.pipette.plantypes.PlanJson
import ai.liquid.pipette.plantypes.PositiveCount
import ai.liquid.pipette.plantypes.PrefillThroughputBenchmark
import ai.liquid.pipette.plantypes.VlMaxMemoryBenchmark
import ai.liquid.pipette.plantypes.VlThroughputBenchmark
import ai.liquid.pipette.plantypes.VlmEvalBenchmark
import ai.liquid.pipette.plantypes.VlmEvalSample

/**
 * The built-in local ladder and smoke definitions, mirroring `pipette-cli/src/benchmarks/standard.rs` and
 * `ios/Pipette/Pipette/Benchmarks/Standard.swift` entry for entry.
 *
 * These are generated on the device rather than synced from the server, so a device can measure before it has a registration or network access, and
 * an operator can run the same ladder the desktop and iOS clients run.
 */
@Suppress("MagicNumber")
object StandardBenchmarks {
  val LADDER_TOKENS: List<Int> = listOf(100, 256, 512, 1024, 2048, 4096, 8192)

  data class InitSummary(val created: Int, val updated: Int)

  fun standardLocalBenchmarks(kinds: Collection<BenchmarkType> = BenchmarkCatalog.RUNNABLE_TYPES): List<BenchmarkDefinition> =
    ladderLocalBenchmarks(kinds) + smokeLocalBenchmarks(kinds)

  private fun ladderLocalBenchmarks(kinds: Collection<BenchmarkType>): List<BenchmarkDefinition> {
    val selected = selectedKinds(kinds)
    return LADDER_TOKENS.flatMap { tokens -> selected.mapNotNull { ladderEntry(it, tokens) } }
  }

  private fun smokeLocalBenchmarks(kinds: Collection<BenchmarkType>): List<BenchmarkDefinition> = selectedKinds(kinds).mapNotNull(::smokeEntry)

  private fun selectedKinds(kinds: Collection<BenchmarkType>): List<BenchmarkType> = BenchmarkType.entries.filter { it in kinds }

  private fun ladderEntry(kind: BenchmarkType, tokens: Int): BenchmarkDefinition? =
    when (kind) {
      BenchmarkType.PREFILL_THROUGHPUT ->
        PrefillThroughputBenchmark(
          benchmarkId = BenchmarkId.of("prefill_throughput_$tokens"),
          parameterPrefillTokens = NonNegativeCount.of(tokens.toLong()),
        )
      BenchmarkType.DECODE_THROUGHPUT ->
        DecodeThroughputBenchmark(
          benchmarkId = BenchmarkId.of("decode_throughput_${tokens}_100"),
          parameterPrefillTokens = NonNegativeCount.of(tokens.toLong()),
          parameterDecodeTokens = PositiveCount.of(100),
        )
      BenchmarkType.END_TO_END_LATENCY ->
        EndToEndLatencyBenchmark(
          benchmarkId = BenchmarkId.of("end_to_end_latency_${tokens}_256"),
          parameterPrefillTokens = NonNegativeCount.of(tokens.toLong()),
          parameterDecodeTokens = PositiveCount.of(256),
        )
      BenchmarkType.MAX_MEMORY_USAGE ->
        MaxMemoryUsageBenchmark(
          benchmarkId = BenchmarkId.of("max_memory_usage_$tokens"),
          parameterPrefillTokens = NonNegativeCount.of(tokens.toLong()),
        )
      BenchmarkType.EVAL,
      BenchmarkType.VLM_EVAL,
      BenchmarkType.VL_THROUGHPUT,
      BenchmarkType.VL_MAX_MEMORY,
      BenchmarkType.VL_SPEC_DECODE -> null
    }

  private fun smokeEntry(kind: BenchmarkType): BenchmarkDefinition? =
    when (kind) {
      BenchmarkType.PREFILL_THROUGHPUT ->
        PrefillThroughputBenchmark(benchmarkId = BenchmarkId.of("prefill_throughput_smoke"), parameterPrefillTokens = NonNegativeCount.of(8))
      BenchmarkType.DECODE_THROUGHPUT ->
        DecodeThroughputBenchmark(
          benchmarkId = BenchmarkId.of("decode_throughput_smoke"),
          parameterPrefillTokens = NonNegativeCount.of(8),
          parameterDecodeTokens = PositiveCount.of(8),
        )
      BenchmarkType.END_TO_END_LATENCY ->
        EndToEndLatencyBenchmark(
          benchmarkId = BenchmarkId.of("end_to_end_latency_smoke"),
          parameterPrefillTokens = NonNegativeCount.of(8),
          parameterDecodeTokens = PositiveCount.of(8),
        )
      BenchmarkType.MAX_MEMORY_USAGE ->
        MaxMemoryUsageBenchmark(benchmarkId = BenchmarkId.of("max_memory_usage_smoke"), parameterPrefillTokens = NonNegativeCount.of(8))
      BenchmarkType.EVAL ->
        EvalBenchmark(
          benchmarkId = BenchmarkId.of("eval_smoke"),
          parameterEvalId = EvalId.of("eval_smoke"),
          parameterDatasetName = "local",
          parameterMaxTokens = PositiveCount.of(4),
          samples = listOf(EvalSample(id = "smoke-1", messages = listOf(mapOf("role" to "user", "content" to "Reply with exactly OK.")))),
        )
      BenchmarkType.VLM_EVAL ->
        VlmEvalBenchmark(
          benchmarkId = BenchmarkId.of("vlm_eval_smoke"),
          parameterLmmsTask = "vlm_eval_smoke",
          parameterDatasetVersion = "local",
          parameterSampleCount = PositiveCount.of(1),
          parameterMaxTokens = PositiveCount.of(4),
          samples =
            listOf(
              VlmEvalSample(
                id = "smoke-1",
                messages =
                  listOf(
                    ChatMessage(
                      role = ChatRole.USER,
                      content =
                        MessageContent.Parts(
                          listOf(ContentPart.Text("Reply with exactly OK."), ContentPart.ImageUrlPart(ImageUrl(SMOKE_PNG_DATA_URI)))
                        ),
                    )
                  ),
              )
            ),
        )
      BenchmarkType.VL_THROUGHPUT ->
        VlThroughputBenchmark(
          benchmarkId = BenchmarkId.of("vl_throughput_smoke"),
          parameterImageWidth = PositiveCount.of(224),
          parameterImageHeight = PositiveCount.of(224),
          parameterTextTokens = NonNegativeCount.of(8),
          parameterDecodeTokens = PositiveCount.of(8),
          parameterNumImages = NonNegativeCount.of(1),
        )
      BenchmarkType.VL_MAX_MEMORY ->
        VlMaxMemoryBenchmark(
          benchmarkId = BenchmarkId.of("vl_max_memory_smoke"),
          parameterImageWidth = PositiveCount.of(224),
          parameterImageHeight = PositiveCount.of(224),
          parameterTextTokens = NonNegativeCount.of(8),
          parameterNumImages = NonNegativeCount.of(1),
        )
      BenchmarkType.VL_SPEC_DECODE -> null
    }

  // A 224x224 PNG in the server's content-array shape, matching `crates/pipette-cli/src/benchmarks/standard.rs`.
  private const val SMOKE_PNG_DATA_URI =
    "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAOAAAADgCAAAAAA/RjU9AAAA3UlEQVR42u3PAQkAAAwDoEVf9MU4HG1g+lwEBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQU" +
      "FBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFB" +
      "QUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBe8MJSoFv1MoF1AAAAAASUVORK5CYII="

  /**
   * Write the standard local benchmarks for [kinds] into [store]'s local half, returning counts of newly created and updated definitions. Idempotent:
   * a second call updates rather than double-creating.
   */
  fun seedStandardLocal(store: BenchmarkStore, kinds: Collection<BenchmarkType> = BenchmarkCatalog.RUNNABLE_TYPES): InitSummary {
    var created = 0
    var updated = 0
    for (definition in standardLocalBenchmarks(kinds)) {
      val id = definition.benchmarkId.value
      val existed = store.readLocal(id) != null
      val json = PlanJson.encodeToString(BenchmarkDefinition.serializer(), definition)
      store.writeLocal(id, json)
      if (existed) updated += 1 else created += 1
    }
    return InitSummary(created = created, updated = updated)
  }
}
