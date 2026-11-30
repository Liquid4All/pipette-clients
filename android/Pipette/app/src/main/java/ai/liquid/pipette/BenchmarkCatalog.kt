package ai.liquid.pipette

import ai.liquid.pipette.plantypes.BenchmarkDefinition
import ai.liquid.pipette.plantypes.BenchmarkType
import ai.liquid.pipette.plantypes.DecodeThroughputBenchmark
import ai.liquid.pipette.plantypes.EndToEndLatencyBenchmark
import ai.liquid.pipette.plantypes.EvalBenchmark
import ai.liquid.pipette.plantypes.MaxMemoryUsageBenchmark
import ai.liquid.pipette.plantypes.NonNegativeCount
import ai.liquid.pipette.plantypes.PositiveCount
import ai.liquid.pipette.plantypes.PrefillThroughputBenchmark
import ai.liquid.pipette.plantypes.VlMaxMemoryBenchmark
import ai.liquid.pipette.plantypes.VlSpecDecodeBenchmark
import ai.liquid.pipette.plantypes.VlThroughputBenchmark
import ai.liquid.pipette.plantypes.VlmEvalBenchmark
import kotlin.math.max
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow

object BenchmarkCatalog {
  // The server-synced catalog, loaded from a BenchmarkStore. Empty until the first successful sync (see BenchmarkSync); there is no bundled fallback,
  // matching iOS. Exposed as a StateFlow so view models re-seed default selection and re-render when a sync replaces it.
  private val _catalog = MutableStateFlow<List<CatalogBenchmark>>(emptyList())

  /** Emits the current catalog and every replacement (startup restore + each completed sync). Collect to react to sync completion. */
  val changes: StateFlow<List<CatalogBenchmark>> = _catalog.asStateFlow()

  /** Populate [all] from the synced [store] and notify [changes] collectors. Call at startup (restore a prior sync) and after each sync completes. */
  fun load(store: BenchmarkStore) {
    _catalog.value = BenchmarkSync.storedDefinitions(store)
  }

  /** Every benchmark the server-synced catalog currently lists. Empty before the first successful sync, then tracks the server exactly. */
  val all: List<CatalogBenchmark>
    get() = _catalog.value

  // The benchmark types the New Job picker offers. `eval`, `vl_throughput`, and `vlm_eval` are excluded: they don't run on this client's ladder
  // path. Matches iOS `BenchmarkCatalog.selectableTypes` exactly.
  //
  // `vl_max_memory` and `vl_spec_decode` decode and stay in [all] (and in the stored index), so the catalog mirrors the server, but are never
  // selectable and never runnable: neither Android engine has a runner for them (parity gaps 14 and 8). See [RUNNABLE_TYPES].
  private val SELECTABLE_TYPES =
    setOf(BenchmarkType.PREFILL_THROUGHPUT, BenchmarkType.DECODE_THROUGHPUT, BenchmarkType.END_TO_END_LATENCY, BenchmarkType.MAX_MEMORY_USAGE)

  /** The kinds an Android engine can run when named explicitly (a headless run, a manifest): every kind but the two VL ones with no runner here. */
  val RUNNABLE_TYPES: Set<BenchmarkType> = BenchmarkType.entries.toSet() - setOf(BenchmarkType.VL_MAX_MEMORY, BenchmarkType.VL_SPEC_DECODE)

  // Upper bound (tokens) on the context a selectable benchmark may require: keeps the heaviest rung (8192, which jetsam-OOMs on phones) out of the
  // picker. Matches iOS `BenchmarkCatalog.contextLimit`.
  private const val CONTEXT_LIMIT = 5000L

  /**
   * Benchmarks advertised in the New Job picker: the four supported ladder types capped to rungs whose required context stays under [CONTEXT_LIMIT].
   * A UI-visibility filter only; hidden benchmarks stay in [all] and remain resolvable via [byId] and the run path. Mirrors iOS
   * `BenchmarkCatalog.selectable(from:)` for full parity.
   */
  val selectable: List<CatalogBenchmark>
    get() = selectable(all)

  /**
   * [items] narrowed to the picker's offering:
   * 1. Keep only the four supported ladder types (drop `eval` and every VL kind).
   * 2. Keep each rung whose required context stays under [CONTEXT_LIMIT] (prefill for prefill/max-memory, prefill + decode for decode/e2e).
   *
   * Pure, exposed for testing the filter without the store. Output is stably sorted by benchmark id.
   */
  fun selectable(items: List<CatalogBenchmark>): List<CatalogBenchmark> =
    items
      .filter { it.type in SELECTABLE_TYPES }
      .filter {
        val ctx = BenchmarkContextSize.required(it.definition)
        ctx != null && ctx < CONTEXT_LIMIT
      }
      .sortedBy { it.benchmarkId.value }

  /** Look up a benchmark in the synced catalog by id. Null if the catalog doesn't list it (use [resolve] to also accept a structurally-parsed id). */
  fun byId(id: String): CatalogBenchmark? = all.firstOrNull { it.benchmarkId.value == id }

  /**
   * Resolve an id to a benchmark: the synced catalog first, else one reconstructed from the structured id ([CatalogBenchmark.parseId]). This is the
   * catalog-independent resolver the run path and result readers use, so a historical or pre-sync id (the four ladder types) still resolves its
   * type/params even when the catalog is empty. Mirrors iOS `BenchmarkCatalog.item(forId:in:)`.
   */
  fun resolve(id: String): CatalogBenchmark? = byId(id) ?: CatalogBenchmark.parseId(id)

  // Display names and picker order, mirroring iOS BenchmarkCatalog.displayName/typeRank. The two VL kinds no Android engine runs have no entry, so
  // they read as their title-cased wire tag and sort last, as any type outside this list does.
  private val TYPE_NAMES: List<Pair<BenchmarkType, String>> =
    listOf(
      BenchmarkType.END_TO_END_LATENCY to "End-to-End Latency",
      BenchmarkType.PREFILL_THROUGHPUT to "Prefill Throughput",
      BenchmarkType.DECODE_THROUGHPUT to "Decode Throughput",
      BenchmarkType.MAX_MEMORY_USAGE to "Max Memory Usage",
      BenchmarkType.VL_THROUGHPUT to "Vision-Language Throughput",
      BenchmarkType.EVAL to "Eval Accuracy",
      BenchmarkType.VLM_EVAL to "VLM Eval Accuracy",
    )

  fun displayName(type: String): String =
    TYPE_NAMES.firstOrNull { it.first.wire == type }?.second ?: type.split("_").joinToString(" ") { part -> part.replaceFirstChar { it.titlecase() } }

  fun matchesSearch(item: CatalogBenchmark, query: String): Boolean {
    val q = query.trim().lowercase()
    if (q.isBlank()) return true
    return listOf(item.benchmarkId.value, item.benchmarkType, displayName(item.benchmarkType), item.label).any { it.lowercase().contains(q) }
  }

  fun typeRank(type: String): Int = TYPE_NAMES.indexOfFirst { it.first.wire == type }.takeIf { it >= 0 } ?: TYPE_NAMES.size
}

object BenchmarkContextSize {
  private const val EVAL_PROMPT_BUDGET = 8192L

  /**
   * The context, in tokens, a benchmark needs, read from its typed parameters. Null for the two VL kinds no Android engine runs, which then size as
   * [perCell]'s default and never pass the picker's cap.
   */
  fun required(definition: BenchmarkDefinition): Long? =
    when (definition) {
      is PrefillThroughputBenchmark -> definition.parameterPrefillTokens.long
      is MaxMemoryUsageBenchmark -> saturatingAdd(definition.parameterPrefillTokens.long, 1)
      is DecodeThroughputBenchmark -> saturatingAdd(definition.parameterPrefillTokens.long, definition.parameterDecodeTokens.long)
      is EndToEndLatencyBenchmark -> saturatingAdd(definition.parameterPrefillTokens.long, definition.parameterDecodeTokens.long)
      is VlThroughputBenchmark -> {
        val imageTokens = saturatingMul(definition.parameterImageWidth.long / 14, definition.parameterImageHeight.long / 14)
        saturatingAdd(saturatingAdd(imageTokens, definition.parameterTextTokens.long), definition.parameterDecodeTokens.long)
      }
      is EvalBenchmark -> saturatingAdd(EVAL_PROMPT_BUDGET, definition.parameterMaxTokens.long)
      is VlmEvalBenchmark -> saturatingAdd(EVAL_PROMPT_BUDGET, definition.parameterMaxTokens.long)
      is VlMaxMemoryBenchmark,
      is VlSpecDecodeBenchmark -> null
    }

  fun effective(userPicked: Int, benchmarks: List<CatalogBenchmark>): Int {
    val required = benchmarks.maxOfOrNull { required(it.definition) ?: 0L } ?: 0L
    return max(userPicked, required.coerceAtMost(Int.MAX_VALUE.toLong()).toInt())
  }

  fun perCell(definition: BenchmarkDefinition): Int {
    val required = required(definition) ?: return 4096
    val value = if (definition is VlThroughputBenchmark) max(required, 8192L) else required
    return value.coerceAtMost(Int.MAX_VALUE.toLong()).toInt()
  }

  private val NonNegativeCount.long: Long
    get() = value.toLong()

  private val PositiveCount.long: Long
    get() = value.toLong()

  private fun saturatingAdd(a: Long, b: Long): Long = if (Long.MAX_VALUE - a < b) Long.MAX_VALUE else a + b

  private fun saturatingMul(a: Long, b: Long): Long = if (a != 0L && Long.MAX_VALUE / a < b) Long.MAX_VALUE else a * b
}
