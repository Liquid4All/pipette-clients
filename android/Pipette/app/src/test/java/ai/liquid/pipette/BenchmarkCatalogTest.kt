package ai.liquid.pipette

import ai.liquid.pipette.fakes.CatalogBenchmarks
import ai.liquid.pipette.fakes.InMemoryBenchmarkStore
import ai.liquid.pipette.plantypes.BenchmarkType
import ai.liquid.pipette.plantypes.DecodeThroughputBenchmark
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * The Android catalog is now driven by the server-synced set (see [BenchmarkSync]); [BenchmarkCatalog.selectable] narrows it exactly like iOS
 * `BenchmarkCatalog.selectable(from:)` — the four ladder types (prefill/decode/e2e/max-memory) whose required context stays under 5000 tokens, with
 * `vl_throughput` and `eval` excluded and the 8192 rung dropped. This guards that parity and the PIP-335 fix (the small variants the old hardcoded
 * ladder retired, plus the server-only `decode_throughput_0_32`, are now offered).
 */
class BenchmarkCatalogTest {
  private val ladder = listOf(100, 256, 512, 1024, 2048, 4096, 8192)

  /** A full server-shaped catalog: every kind across the full ladder, plus a pure-decode variant, a VL size, and an eval. */
  private fun serverCatalog(): List<CatalogBenchmark> {
    val list = mutableListOf<CatalogBenchmark>()
    for (t in ladder) {
      list += CatalogBenchmarks.prefill("prefill_throughput_$t", t)
      list += CatalogBenchmarks.decode("decode_throughput_${t}_100", t, 100)
      list += CatalogBenchmarks.endToEnd("end_to_end_latency_${t}_256", t, 256)
      list += CatalogBenchmarks.maxMemory("max_memory_usage_$t", t)
    }
    // A pure-decode variant the server lists but the old hardcoded ladder never produced — one of the four PIP-335 reported missing on Android.
    list += CatalogBenchmarks.decode("decode_throughput_0_32", 0, 32)
    list += CatalogBenchmarks.vl("vl_throughput_256x256_32_128", 256, 256, 32, 128)
    list += CatalogBenchmarks.eval("eval_smoke", "eval_smoke", "local", 4)
    // The two VL kinds the mirror decodes and no Android engine runs.
    list += CatalogBenchmarks.parse(CatalogBenchmarks.VL_MAX_MEMORY_JSON)
    list += CatalogBenchmarks.parse(CatalogBenchmarks.VL_SPEC_DECODE_JSON)
    return list
  }

  @Test
  fun selectableMatchesIosContextCap() {
    val actual = BenchmarkCatalog.selectable(serverCatalog()).map { it.benchmarkId.toString() }.toSet()
    val expected =
      setOf(
        // prefill_throughput: prefill < 5000 → 100..4096 (8192 dropped)
        "prefill_throughput_100",
        "prefill_throughput_256",
        "prefill_throughput_512",
        "prefill_throughput_1024",
        "prefill_throughput_2048",
        "prefill_throughput_4096",
        // decode_throughput: prefill + decode < 5000 → 100..4096, plus the pure-decode 0_32
        "decode_throughput_0_32",
        "decode_throughput_100_100",
        "decode_throughput_256_100",
        "decode_throughput_512_100",
        "decode_throughput_1024_100",
        "decode_throughput_2048_100",
        "decode_throughput_4096_100",
        // end_to_end_latency: prefill + 256 < 5000 → 100..4096
        "end_to_end_latency_100_256",
        "end_to_end_latency_256_256",
        "end_to_end_latency_512_256",
        "end_to_end_latency_1024_256",
        "end_to_end_latency_2048_256",
        "end_to_end_latency_4096_256",
        // max_memory_usage: prefill + 1 < 5000 → 100..4096
        "max_memory_usage_100",
        "max_memory_usage_256",
        "max_memory_usage_512",
        "max_memory_usage_1024",
        "max_memory_usage_2048",
        "max_memory_usage_4096",
      )
    assertEquals(expected, actual)
  }

  @Test
  fun theFourReportedMissingVariantsAreNowSelectable() {
    val ids = BenchmarkCatalog.selectable(serverCatalog()).map { it.benchmarkId.toString() }.toSet()
    // PIP-335: the four the user reported missing on Android.
    listOf("decode_throughput_0_32", "decode_throughput_100_100", "max_memory_usage_100", "prefill_throughput_100").forEach { id ->
      assertTrue("$id must be selectable", ids.contains(id))
    }
  }

  @Test
  fun selectableExcludesHeavyRungAndUnsupportedTypes() {
    val ids = BenchmarkCatalog.selectable(serverCatalog()).map { it.benchmarkId.toString() }
    assertTrue("8192 rung is too heavy for phones", ids.none { it.substringAfterLast('_') == "8192" || it.contains("_8192_") })
    assertTrue("vl_throughput is not offered in the picker", ids.none { it.startsWith("vl_throughput") })
    assertTrue("eval is not offered in the picker", ids.none { it.startsWith("eval") })
  }

  @Test
  fun selectableIsStablySortedById() {
    val ids = BenchmarkCatalog.selectable(serverCatalog()).map { it.benchmarkId.toString() }
    assertEquals(ids.sorted(), ids)
  }

  @Test
  fun emptyCatalogYieldsEmptySelectable() {
    assertTrue(BenchmarkCatalog.selectable(emptyList()).isEmpty())
  }

  @Test
  fun loadPopulatesAllAndResolvesHiddenIdsById() {
    val store = InMemoryBenchmarkStore()
    store.writeIndex(CatalogBenchmarks.indexJson(serverCatalog()))
    try {
      BenchmarkCatalog.load(store)
      // `all` keeps everything (VL, eval, 8192) so historical results resolve, even though they aren't selectable.
      assertNotNull("server-only decode variant resolves", BenchmarkCatalog.byId("decode_throughput_0_32"))
      assertNotNull("hidden 8192 rung still resolves via byId", BenchmarkCatalog.byId("prefill_throughput_8192"))
      assertNotNull("VL resolves via byId", BenchmarkCatalog.byId("vl_throughput_256x256_32_128"))
      assertNull(BenchmarkCatalog.byId("not_a_benchmark"))
      val decode = BenchmarkCatalog.byId("decode_throughput_512_100")
      val typed = decode?.definition as DecodeThroughputBenchmark
      assertEquals(512, typed.parameterPrefillTokens.value)
      assertEquals(100, typed.parameterDecodeTokens.value)
      // The two VL kinds with no Android runner are cached and resolvable, so a historical id still names them.
      assertNotNull(BenchmarkCatalog.byId("vl_max_memory_224x336_t0_f2"))
      assertNotNull(BenchmarkCatalog.byId("vl_spec_decode_mmspec_test_gqa_k8"))
    } finally {
      // Reset the shared singleton so other tests see an empty catalog.
      BenchmarkCatalog.load(InMemoryBenchmarkStore())
    }
  }

  @Test
  fun typeDisplayNamesAndRanksMatchCanonicalOrder() {
    // Mirrors iOS BenchmarkCatalog.displayName/typeRank exactly.
    val expected =
      listOf(
        Triple("end_to_end_latency", "End-to-End Latency", 0),
        Triple("prefill_throughput", "Prefill Throughput", 1),
        Triple("decode_throughput", "Decode Throughput", 2),
        Triple("max_memory_usage", "Max Memory Usage", 3),
        Triple("vl_throughput", "Vision-Language Throughput", 4),
        Triple("eval", "Eval Accuracy", 5),
      )
    expected.forEach { (wire, name, rank) ->
      assertEquals(name, BenchmarkCatalog.displayName(wire))
      assertEquals(rank, BenchmarkCatalog.typeRank(wire))
    }
  }

  @Test
  fun matchesSearchByIdTypeAndLabel() {
    val decode = CatalogBenchmarks.decode("decode_throughput_512_100", 512, 100)
    assertTrue(BenchmarkCatalog.matchesSearch(decode, ""))
    assertTrue(BenchmarkCatalog.matchesSearch(decode, "decode"))
    assertTrue(BenchmarkCatalog.matchesSearch(decode, "512"))
    assertFalse(BenchmarkCatalog.matchesSearch(decode, "prefill"))
  }

  @Test
  fun onlyTheMemoryKindsAndSpecDecodeRequireAFreshLoad() {
    // Asserted over the whole enum rather than the one true case, so a new benchmark type has to answer this question deliberately instead of
    // defaulting to "reuse the resident model". Mirrors iOS `BenchmarkType.requiresFreshLoad`, whose set this is now that the enum is the mirror's.
    assertEquals(
      setOf(BenchmarkType.MAX_MEMORY_USAGE, BenchmarkType.VL_MAX_MEMORY, BenchmarkType.VL_SPEC_DECODE),
      BenchmarkType.entries.filter { it.requiresFreshLoad }.toSet(),
    )
  }

  @Test
  fun onlyVisionKindsRequireAVisionProjector() {
    assertEquals(
      setOf(BenchmarkType.VL_THROUGHPUT, BenchmarkType.VL_MAX_MEMORY, BenchmarkType.VL_SPEC_DECODE, BenchmarkType.VLM_EVAL),
      BenchmarkType.entries.filter { it.requiresVisionProjector }.toSet(),
    )
  }

  @Test
  fun theVlKindsWithNoAndroidRunnerDecodeButAreNeverSelectable() {
    // Both decode (the sync keeps them), and neither is offered or runnable when named.
    val ids = BenchmarkCatalog.selectable(serverCatalog()).map { it.benchmarkId.value }
    assertFalse("vl_max_memory is never offered", ids.contains("vl_max_memory_224x336_t0_f2"))
    assertFalse("vl_spec_decode is never offered", ids.contains("vl_spec_decode_mmspec_test_gqa_k8"))
    assertFalse(BenchmarkType.VL_MAX_MEMORY in BenchmarkCatalog.RUNNABLE_TYPES)
    assertFalse(BenchmarkType.VL_SPEC_DECODE in BenchmarkCatalog.RUNNABLE_TYPES)
  }

  @Test
  fun anIdTheCatalogLacksIsRebuiltOntoTheMirrorWithItsEncodingAsTheEngineInput() {
    // The parseId fallback: no catalog, so the run path rebuilds the ladder definition from the id and hands the engine its PlanJson encoding.
    val rebuilt = checkNotNull(BenchmarkCatalog.resolve("decode_throughput_512_100"))
    val typed = rebuilt.definition as DecodeThroughputBenchmark
    assertEquals(512, typed.parameterPrefillTokens.value)
    assertEquals(100, typed.parameterDecodeTokens.value)
    assertEquals(
      """{"benchmark_type":"decode_throughput","benchmark_id":"decode_throughput_512_100","parameter_prefill_tokens":512,""" +
        """"parameter_decode_tokens":100,"parameter_batch_size":1}""",
      rebuilt.sourceJson,
    )
    // A decode count of zero is one the crate refuses, so the id rebuilds to nothing rather than to a run of nothing.
    assertNull(CatalogBenchmark.parseId("decode_throughput_512_0"))
    assertNull(CatalogBenchmark.parseId("vl_throughput_256x256_32_128"))
  }
}
