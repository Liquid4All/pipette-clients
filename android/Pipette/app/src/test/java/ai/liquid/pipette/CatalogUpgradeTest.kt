package ai.liquid.pipette

import ai.liquid.pipette.fakes.CatalogBenchmarks
import ai.liquid.pipette.fakes.InMemoryBenchmarkStore
import java.io.File
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

/**
 * Finding 5: the catalog is empty after upgrading from `main` until the first successful sync.
 *
 * #1759 moved the synced list from `<dir>/index.json` to `<dir>/state/index.json` and deliberately never reads the old file, so that a stale ETag
 * cannot pin the new build to the old build's filtered rows. The side effect: from the upgrade until a sync succeeds, [BenchmarkCatalog] holds
 * nothing, and everything that resolves parameters through it ([CompletedResultsCsvExporter]'s `benchmark_parameters` and VL metrics) falls back to
 * parsing the id, or to nothing. On a Pixel 8a the CSV showed a VL result as 6.72 instead of 13.14 in that window; a device that upgrades offline
 * stays that way.
 *
 * The first test pins the user-visible contract (rows the device already had stay resolvable); the second pins #1759's intent, so the fix cannot be
 * "read the old files as before".
 */
class CatalogUpgradeTest {
  @get:Rule val tmp = TemporaryFolder()

  private val prefill = CatalogBenchmarks.prefill("prefill_throughput_512", 512)
  private val vl = CatalogBenchmarks.vl("vl_throughput_qa_custom", width = 256, height = 256, textTokens = 16, decodeTokens = 64)

  /** A `benchmarks/` directory as `main` leaves it: the kept list and its ETag at the top level, details under `detail/`. */
  private fun mainLayout(): File =
    tmp.newFolder("benchmarks").apply {
      File(this, "index.json").writeText(listOf(prefill, vl).joinToString(",", "[", "]") { it.sourceJson })
      File(this, "sync.json").writeText("""{"etag":"W/\"main-etag\""}""")
      File(this, "detail").mkdirs()
    }

  @After
  fun tearDown() {
    BenchmarkCatalog.load(InMemoryBenchmarkStore())
  }

  @Test
  fun benchmarksTheDeviceAlreadyHadStayInTheCatalogBeforeTheFirstSync() {
    BenchmarkCatalog.load(FileBenchmarkStore(mainLayout()))

    assertEquals(
      "catalog after upgrade, before any sync",
      listOf("prefill_throughput_512", "vl_throughput_qa_custom"),
      BenchmarkCatalog.all.map { it.benchmarkId.value }.sorted(),
    )
    assertEquals(vl.definition, BenchmarkCatalog.resolve("vl_throughput_qa_custom")?.definition)
  }

  @Test
  fun theOldEtagIsNeverReusedSoTheFirstSyncIsAFullPull() {
    val store = FileBenchmarkStore(mainLayout())

    assertFalse("the new store hands back main's ETag", store.readSyncState().orEmpty().contains("main-etag"))
  }
}
