package ai.liquid.pipette

import ai.liquid.pipette.fakes.CatalogBenchmarks
import ai.liquid.pipette.fakes.InMemoryBenchmarkStore
import ai.liquid.pipette.plantypes.BenchmarkType
import java.util.concurrent.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.TimeoutCancellationException
import kotlinx.coroutines.async
import kotlinx.coroutines.cancel
import kotlinx.coroutines.delay
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeoutOrNull
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * Drives [BenchmarkSync] entirely off-device against an [InMemoryBenchmarkStore] and fake fetchers, mirroring iOS `BenchmarkSyncTests`: the two-level
 * ETag-conditional pull, tolerant parsing, per-id 304/failure handling, and detail pruning.
 */
class BenchmarkSyncTest {
  private val noLog: (String) -> Unit = {}

  /** A decode entry's JSON text, as a server would send it. */
  private fun def(id: String, prefill: Int, decode: Int): String = CatalogBenchmarks.decode(id, prefill, decode).sourceJson

  private fun listBody(vararg entries: String): String = entries.joinToString(",", prefix = "[", postfix = "]")

  private fun ok(body: String, etag: String?) = ManagementClient.ConditionalGet(body, etag)

  private fun notModified(etag: String?) = ManagementClient.ConditionalGet(null, etag)

  /** A detail fetcher that echoes each id back as its own valid definition (prefill/decode derived from the id ordinal is irrelevant). */
  private fun echoDetails(etag: String? = "d1") = BenchmarkSync.DetailFetcher { _, id, _ -> ok(def(id, 1, 1), etag) }

  /** Local ids are the seeded ones the remote catalog does not also carry: a collided id is remote, because the catalog is remote-wins. */
  @Test
  fun localBenchmarkIdsExcludeRemoteShadowedSeeds() {
    val store = InMemoryBenchmarkStore()
    store.writeLocal("local_1", def("local_1", 1, 1))
    store.writeLocal("shared_1", def("shared_1", 1, 1))
    store.writeIndex(listBody(def("shared_1", 1, 1)))

    assertEquals(setOf("local_1"), BenchmarkSync.localBenchmarkIds(store))
  }

  @Test
  fun listModifiedKeepsOnlyParseableAndPersistsIndex() = runBlocking {
    val store = InMemoryBenchmarkStore()
    val unknown = """{"benchmark_id":"weird_1","benchmark_type":"teleport_latency","parameter_prefill_tokens":1}"""
    val body = listBody(def("decode_throughput_100_100", 100, 100), unknown, def("decode_throughput_0_32", 0, 32))
    val fetchList = BenchmarkSync.ListFetcher { _, _ -> ok(body, "list-v1") }

    val count = BenchmarkSync.sync("https://s", store, fetchList, echoDetails(), noLog)

    assertEquals(2, count)
    val storedIds = BenchmarkSync.storedDefinitions(store).map { it.benchmarkId.toString() }.toSet()
    assertEquals(setOf("decode_throughput_100_100", "decode_throughput_0_32"), storedIds)
    // Sync state records the list ETag and the per-id detail ETags for the kept ids only.
    val state = BenchmarkSync.SyncState.fromJson(JSONObject(store.readSyncState()!!))
    assertEquals("list-v1", state.benchmarksEtag)
    assertEquals(2, state.benchmarkCount)
    assertEquals(setOf("decode_throughput_100_100", "decode_throughput_0_32"), state.benchmarkEtags.keys)
    assertNotNull(store.readDetail("decode_throughput_0_32"))
    // The list is stored as the server sent it, the skipped row included, so a later 304 cannot hide a row a newer build reads.
    assertEquals(body, store.readIndex())
  }

  @Test
  fun aRowAnOlderSyncSkippedReadsAfterA304() = runBlocking {
    // #1756: the CLI and iOS stored a list one build had filtered under that list's ETag, so a 304 kept handing a later build the old filter.
    // The stored list is whole; what reads is decided when it is read.
    val store = InMemoryBenchmarkStore()
    val body = listBody(def("decode_throughput_100_100", 100, 100), def("decode_throughput_0_32", 0, 32))
    store.writeIndex(body)
    store.writeSyncState(BenchmarkSync.SyncState(1, "list-v1", emptyMap()).toJson().toString())
    val fetchList = BenchmarkSync.ListFetcher { _, _ -> notModified("list-v1") }

    val count = BenchmarkSync.sync("https://s", store, fetchList, echoDetails(), noLog)

    assertEquals(2, count)
    assertEquals(
      setOf("decode_throughput_100_100", "decode_throughput_0_32"),
      BenchmarkSync.storedDefinitions(store).map { it.benchmarkId.toString() }.toSet(),
    )
  }

  @Test
  fun aSkippedRowsDetailIsKeptByThePrune() = runBlocking {
    // A detail a newer build cached for a row this build skips stays, as the CLI's prune keeps every id the list names.
    val store = InMemoryBenchmarkStore()
    store.writeDetail("weird_1", "{}")
    val unknown = """{"benchmark_id":"weird_1","benchmark_type":"teleport_latency"}"""
    val fetchList = BenchmarkSync.ListFetcher { _, _ -> ok(listBody(def("decode_throughput_100_100", 100, 100), unknown), "v1") }

    BenchmarkSync.sync("https://s", store, fetchList, echoDetails(), noLog)

    assertNotNull(store.readDetail("weird_1"))
  }

  @Test
  fun theFileStoreNeverReadsTheFilteredLayoutOfOlderBuilds() {
    val dir = kotlin.io.path.createTempDirectory("benchmarks").toFile()
    try {
      // What an older build left: a filtered list and the ETag that would earn it a 304.
      java.io.File(dir, "index.json").writeText("[]")
      java.io.File(dir, "sync.json").writeText(BenchmarkSync.SyncState(0, "old-etag", emptyMap()).toJson().toString())
      val store = FileBenchmarkStore(dir)

      assertNull(store.readIndex())
      assertNull(store.readSyncState())
      store.writeIndex("[1]")
      store.writeSyncState("{}")
      assertEquals("[1]", store.readIndex())
      assertEquals("{}", store.readSyncState())
      assertEquals("[]", java.io.File(dir, "index.json").readText())
      assertTrue("the old sync file keeps the old build's state", java.io.File(dir, "sync.json").readText().contains("old-etag"))
    } finally {
      dir.deleteRecursively()
    }
  }

  @Test
  fun knownTypeMissingARequiredParameterIsSkippedAndLoggedAsAnError() = runBlocking {
    // The gap PIP-248 closes on Android. These parameters used to be read with `optInt`, so a
    // decode_throughput with no parameter_decode_tokens decoded to zero tokens and was stored and
    // *run*, producing a measurement of nothing that no consumer could tell from a real one. iOS and
    // the Rust client have always rejected it.
    val store = InMemoryBenchmarkStore()
    val infoLines = mutableListOf<String>()
    val errorLines = mutableListOf<String>()
    val incomplete = """{"benchmark_id":"decode_throughput_128_64","benchmark_type":"decode_throughput","parameter_prefill_tokens":128}"""
    val body = listBody(def("decode_throughput_100_100", 100, 100), incomplete)
    val fetchList = BenchmarkSync.ListFetcher { _, _ -> ok(body, "list-v1") }

    val count = BenchmarkSync.sync("https://s", store, fetchList, echoDetails(), { infoLines += it }, { errorLines += it })

    assertEquals(1, count)
    assertEquals(setOf("decode_throughput_100_100"), BenchmarkSync.storedDefinitions(store).map { it.benchmarkId.toString() }.toSet())
    // A known type we can't read means server and client disagree about a shape both implement, so
    // it rides the error sink rather than being lost among routine sync chatter.
    assertTrue(
      "expected a schema-mismatch error, got $errorLines",
      errorLines.any { it.contains("decode_throughput_128_64") && it.contains("schema mismatch") },
    )
  }

  @Test
  fun unrecognizedTypeIsSkippedQuietlyRatherThanAsAnError() = runBlocking {
    // The other arm, and why the two are split: a newer server catalog reaching an older client is
    // expected. Reporting it as an error would train readers to ignore the error sink, which is
    // where the schema mismatch above has to be visible.
    val store = InMemoryBenchmarkStore()
    val infoLines = mutableListOf<String>()
    val errorLines = mutableListOf<String>()
    val unknown = """{"benchmark_id":"teleport_1","benchmark_type":"teleport_latency","parameter_prefill_tokens":1}"""
    val fetchList = BenchmarkSync.ListFetcher { _, _ -> ok(listBody(def("decode_throughput_100_100", 100, 100), unknown), "list-v1") }

    val count = BenchmarkSync.sync("https://s", store, fetchList, echoDetails(), { infoLines += it }, { errorLines += it })

    assertEquals(1, count)
    assertTrue("unknown types must not reach the error sink, got $errorLines", errorLines.isEmpty())
    assertTrue(
      "expected a quiet skip line, got $infoLines",
      infoLines.any { it.contains("teleport_1") && it.contains("unrecognized benchmark_type") },
    )
  }

  @Test
  fun listNotModifiedReusesCachedIndex() = runBlocking {
    val store = InMemoryBenchmarkStore()
    store.writeIndex(listBody(def("decode_throughput_256_100", 256, 100)))
    val fetchList =
      BenchmarkSync.ListFetcher { _, ifNoneMatch ->
        assertEquals("prev-etag", ifNoneMatch)
        notModified("prev-etag")
      }
    store.writeSyncState(BenchmarkSync.SyncState(1, "prev-etag", emptyMap()).toJson().toString())

    val count = BenchmarkSync.sync("https://s", store, fetchList, echoDetails(), noLog)

    assertEquals(1, count)
    assertNotNull(store.readDetail("decode_throughput_256_100"))
  }

  @Test
  fun listNotModifiedWithNoCacheReturnsZero() = runBlocking {
    val store = InMemoryBenchmarkStore()
    val fetchList = BenchmarkSync.ListFetcher { _, _ -> notModified(null) }
    val count = BenchmarkSync.sync("https://s", store, fetchList, echoDetails(), noLog)
    assertEquals(0, count)
  }

  @Test
  fun staleDetailFilesArePrunedWhenBenchmarkLeavesCatalog() = runBlocking {
    val store = InMemoryBenchmarkStore()
    // Pre-seed a detail for a benchmark that the new list no longer contains.
    store.writeDetail("decode_throughput_999_100", "{}")
    val body = listBody(def("decode_throughput_100_100", 100, 100))
    val fetchList = BenchmarkSync.ListFetcher { _, _ -> ok(body, "v1") }

    BenchmarkSync.sync("https://s", store, fetchList, echoDetails(), noLog)

    assertNull("removed benchmark's detail is pruned", store.readDetail("decode_throughput_999_100"))
    assertNotNull(store.readDetail("decode_throughput_100_100"))
  }

  @Test
  fun detailNotModifiedKeepsCachedDetailAndEtag() = runBlocking {
    val store = InMemoryBenchmarkStore()
    store.writeDetail("decode_throughput_100_100", def("decode_throughput_100_100", 100, 100))
    val body = listBody(def("decode_throughput_100_100", 100, 100))
    val fetchList = BenchmarkSync.ListFetcher { _, _ -> ok(body, "v1") }
    val fetchDetail =
      BenchmarkSync.DetailFetcher { _, id, ifNoneMatch ->
        assertEquals("cached-detail-etag", ifNoneMatch)
        notModified("cached-detail-etag")
      }
    store.writeSyncState(BenchmarkSync.SyncState(1, "v0", mapOf("decode_throughput_100_100" to "cached-detail-etag")).toJson().toString())

    BenchmarkSync.sync("https://s", store, fetchList, fetchDetail, noLog)

    assertNotNull(store.readDetail("decode_throughput_100_100"))
    val state = BenchmarkSync.SyncState.fromJson(JSONObject(store.readSyncState()!!))
    assertEquals("cached-detail-etag", state.benchmarkEtags["decode_throughput_100_100"])
  }

  @Test
  fun list304WithoutCachedIndexDropsEtagSoNextSyncRefetches() = runBlocking {
    val store = InMemoryBenchmarkStore()
    store.writeSyncState(BenchmarkSync.SyncState(1, "stale-list-etag", emptyMap()).toJson().toString())
    val fetchList = BenchmarkSync.ListFetcher { _, _ -> notModified("stale-list-etag") }
    val fetchDetail = BenchmarkSync.DetailFetcher { _, _, _ -> notModified("detail-etag") }

    val count = BenchmarkSync.sync("https://s", store, fetchList, fetchDetail, noLog, noLog)

    assertEquals(0, count)
    val state = BenchmarkSync.SyncState.fromJson(JSONObject(store.readSyncState()!!))
    assertNull(state.benchmarksEtag)
  }

  @Test
  fun list304WhenReadIndexThrowsDropsEtagSoNextSyncRefetches() = runBlocking {
    val store =
      object : BenchmarkStore {
        private val delegate = InMemoryBenchmarkStore()

        override fun readIndex(): String = error("simulated disk read failure")

        override fun writeIndex(json: String) = delegate.writeIndex(json)

        override fun readDetail(id: String): String? = delegate.readDetail(id)

        override fun writeDetail(id: String, json: String) = delegate.writeDetail(id, json)

        override fun pruneDetails(keeping: Collection<String>) = delegate.pruneDetails(keeping)

        override fun readSyncState(): String? = delegate.readSyncState()

        override fun writeSyncState(json: String) = delegate.writeSyncState(json)

        override fun readLocal(id: String): String? = delegate.readLocal(id)

        override fun writeLocal(id: String, json: String) = delegate.writeLocal(id, json)

        override fun readLocalAll(): List<String> = delegate.readLocalAll()

        override fun clearRemote() = delegate.clearRemote()
      }
    store.writeSyncState(BenchmarkSync.SyncState(1, "stale-list-etag", emptyMap()).toJson().toString())
    val fetchList = BenchmarkSync.ListFetcher { _, _ -> notModified("stale-list-etag") }
    val fetchDetail = BenchmarkSync.DetailFetcher { _, _, _ -> notModified("detail-etag") }

    val count = BenchmarkSync.sync("https://s", store, fetchList, fetchDetail, noLog, noLog)

    assertEquals(0, count)
    val state = BenchmarkSync.SyncState.fromJson(JSONObject(store.readSyncState()!!))
    assertNull(state.benchmarksEtag)
  }

  @Test
  fun unparseableDetailIsDroppedWithoutEtag() = runBlocking {
    val store = InMemoryBenchmarkStore()
    val body = listBody(def("decode_throughput_100_100", 100, 100))
    val fetchList = BenchmarkSync.ListFetcher { _, _ -> ok(body, "v1") }
    val fetchDetail = BenchmarkSync.DetailFetcher { _, _, _ -> ok("{ not a benchmark }", "bad-etag") }

    val count = BenchmarkSync.sync("https://s", store, fetchList, fetchDetail, noLog, noLog)

    // The benchmark still counts (it's in the index), but its detail isn't stored and its ETag is dropped so it re-fetches next time.
    assertEquals(1, count)
    assertNull(store.readDetail("decode_throughput_100_100"))
    val state = BenchmarkSync.SyncState.fromJson(JSONObject(store.readSyncState()!!))
    assertTrue(state.benchmarkEtags.isEmpty())
  }

  @Test
  fun perIdFailureDoesNotAbortTheSync() = runBlocking {
    val store = InMemoryBenchmarkStore()
    val body = listBody(def("decode_throughput_100_100", 100, 100), def("decode_throughput_256_100", 256, 100))
    val fetchList = BenchmarkSync.ListFetcher { _, _ -> ok(body, "v1") }
    val fetchDetail =
      BenchmarkSync.DetailFetcher { _, id, _ -> if (id == "decode_throughput_100_100") error("boom") else ok(def(id, 256, 100), "d1") }

    val count = BenchmarkSync.sync("https://s", store, fetchList, fetchDetail, noLog, noLog)

    assertEquals(2, count)
    assertNull("failed id has no detail", store.readDetail("decode_throughput_100_100"))
    assertNotNull("the other id still synced", store.readDetail("decode_throughput_256_100"))
  }

  @Test
  fun malformedListFailsWithoutClobberingTheCachedCatalog() = runBlocking {
    val store = InMemoryBenchmarkStore()
    // A good cached catalog + detail from a prior sync.
    store.writeIndex(listBody(def("decode_throughput_256_100", 256, 100)))
    store.writeDetail("decode_throughput_256_100", def("decode_throughput_256_100", 256, 100))
    // Server returns a 200 whose body isn't a JSON array (truncated/garbage).
    val fetchList = BenchmarkSync.ListFetcher { _, _ -> ok("{ not an array", "v1") }

    val failed = runCatching { BenchmarkSync.sync("https://s", store, fetchList, echoDetails(), noLog) }.isFailure

    assertTrue("malformed list must fail the sync, not return empty", failed)
    // The last good catalog and its detail survive — no empty index written, no prune.
    assertEquals(setOf("decode_throughput_256_100"), BenchmarkSync.storedDefinitions(store).map { it.benchmarkId.toString() }.toSet())
    assertNotNull(store.readDetail("decode_throughput_256_100"))
  }

  @Test
  fun detail304WithoutCachedBodyDropsEtagSoNextSyncRefetches() = runBlocking {
    val store = InMemoryBenchmarkStore()
    val body = listBody(def("decode_throughput_100_100", 100, 100))
    val fetchList = BenchmarkSync.ListFetcher { _, _ -> ok(body, "v1") }
    // Prior ETag recorded, but the cached detail file is gone (pruned/lost) — a 304 with no body would otherwise strand it forever.
    store.writeSyncState(BenchmarkSync.SyncState(1, "v0", mapOf("decode_throughput_100_100" to "stale-etag")).toJson().toString())
    val fetchDetail = BenchmarkSync.DetailFetcher { _, _, _ -> notModified("stale-etag") }

    BenchmarkSync.sync("https://s", store, fetchList, fetchDetail, noLog)

    val state = BenchmarkSync.SyncState.fromJson(JSONObject(store.readSyncState()!!))
    assertTrue("ETag dropped when no cached detail survives", state.benchmarkEtags.isEmpty())
  }

  @Test
  fun entriesTheCrateRefusesAreSkippedAndReported() = runBlocking {
    // Each of these passed the old hand-written parser: it checked the id for non-emptiness only, and read counts with `getInt`, which takes a zero
    // and truncates 2147483648 to a negative int. The mirror refuses all three, as the crate, iOS and the CLI do.
    val store = InMemoryBenchmarkStore()
    val infoLines = mutableListOf<String>()
    val errorLines = mutableListOf<String>()
    val slashId =
      """{"benchmark_id":"remote/decode_throughput_1_1","benchmark_type":"decode_throughput",""" +
        """"parameter_prefill_tokens":1,"parameter_decode_tokens":1}"""
    val zeroDecode =
      """{"benchmark_id":"decode_throughput_512_0","benchmark_type":"decode_throughput",""" +
        """"parameter_prefill_tokens":512,"parameter_decode_tokens":0}"""
    val pastInt32 = """{"benchmark_id":"prefill_throughput_huge","benchmark_type":"prefill_throughput","parameter_prefill_tokens":2147483648}"""
    val fetchList =
      BenchmarkSync.ListFetcher { _, _ -> ok(listBody(def("decode_throughput_100_100", 100, 100), slashId, zeroDecode, pastInt32), "v1") }

    val count = BenchmarkSync.sync("https://s", store, fetchList, echoDetails(), { infoLines += it }, { errorLines += it })

    assertEquals(1, count)
    assertEquals(listOf("decode_throughput_100_100"), BenchmarkSync.storedDefinitions(store).map { it.benchmarkId.value })
    listOf("remote/decode_throughput_1_1", "decode_throughput_512_0", "prefill_throughput_huge").forEach { id ->
      assertTrue(
        "expected $id reported as a schema mismatch, got $errorLines",
        errorLines.any { it.contains("\"$id\"") && it.contains("schema mismatch") },
      )
    }
    assertTrue("refusals are not quiet skips, got $infoLines", infoLines.none { it.contains("skipping") })
  }

  @Test
  fun anUnknownTypeIsQuietEvenWithAnIdTheCrateWouldRefuse() = runBlocking {
    // Classified by the type tag before the decode, so an entry of a kind this client does not know stays version skew however malformed the rest is.
    val store = InMemoryBenchmarkStore()
    val errorLines = mutableListOf<String>()
    val infoLines = mutableListOf<String>()
    val unknown = """{"benchmark_id":"remote/teleport_1","benchmark_type":"teleport_latency"}"""
    val untyped = """{"benchmark_id":"untyped_1"}"""
    val fetchList = BenchmarkSync.ListFetcher { _, _ -> ok(listBody(unknown, untyped, def("decode_throughput_100_100", 100, 100)), "v1") }

    val count = BenchmarkSync.sync("https://s", store, fetchList, echoDetails(), { infoLines += it }, { errorLines += it })

    assertEquals(1, count)
    assertTrue("unknown types must not reach the error sink, got $errorLines", errorLines.isEmpty())
    assertTrue(infoLines.any { it.contains("remote/teleport_1") && it.contains("unrecognized benchmark_type \"teleport_latency\"") })
    assertTrue(infoLines.any { it.contains("untyped_1") && it.contains("unrecognized benchmark_type \"nil\"") })
  }

  @Test
  fun theVlKindsWithNoAndroidRunnerAreCachedButNotSelectable() = runBlocking {
    // The old parser had no case for either and skipped them as unknown types. The mirror decodes both, so the cache holds the server's catalog;
    // the picker still leaves them out, because no Android engine runs them.
    val store = InMemoryBenchmarkStore()
    val errorLines = mutableListOf<String>()
    val decode = def("decode_throughput_100_100", 100, 100)
    val body = listBody(decode, CatalogBenchmarks.VL_MAX_MEMORY_JSON, CatalogBenchmarks.VL_SPEC_DECODE_JSON)
    val fetchList = BenchmarkSync.ListFetcher { _, _ -> ok(body, "v1") }
    val fetchDetail =
      BenchmarkSync.DetailFetcher { _, id, _ ->
        val entry = listOf(decode, CatalogBenchmarks.VL_MAX_MEMORY_JSON, CatalogBenchmarks.VL_SPEC_DECODE_JSON).first { it.contains("\"$id\"") }
        ok(entry, "d1")
      }

    val count = BenchmarkSync.sync("https://s", store, fetchList, fetchDetail, noLog, { errorLines += it })

    assertEquals(3, count)
    assertTrue("nothing is refused, got $errorLines", errorLines.isEmpty())
    assertEquals(body, store.readIndex())
    assertNotNull(store.readDetail("vl_spec_decode_mmspec_test_gqa_k8"))
    val stored = BenchmarkSync.storedDefinitions(store)
    assertEquals(listOf(BenchmarkType.DECODE_THROUGHPUT, BenchmarkType.VL_MAX_MEMORY, BenchmarkType.VL_SPEC_DECODE), stored.map { it.type })
    val selectable = BenchmarkCatalog.selectable(stored).map { it.benchmarkId.value }
    assertEquals(listOf("decode_throughput_100_100"), selectable)
    assertFalse(selectable.any { it.startsWith("vl_") })
  }

  @Test
  fun theIndexHoldsEachKeptEntryAsTheServerSentIt() = runBlocking {
    // Keys out of the mirror's order, a field it does not model, and a `/` inside a string. org.json's re-serialization reordered the keys and
    // escaped the slash as `\/`; the index is now the list the server sent, so it reads back byte for byte, the skipped entry included (#1756).
    val store = InMemoryBenchmarkStore()
    val kept =
      """{"parameter_decode_tokens":100,"note":"a/b","benchmark_type":"decode_throughput","parameter_prefill_tokens":100,""" +
        """"benchmark_id":"decode_throughput_100_100","parameter_batch_size":1}"""
    val skipped = """{"benchmark_id":"teleport_1","benchmark_type":"teleport_latency"}"""
    val alsoKept = """{"benchmark_type":"max_memory_usage","benchmark_id":"max_memory_usage_512","parameter_prefill_tokens":512}"""
    val fetchList = BenchmarkSync.ListFetcher { _, _ -> ok(listBody(kept, skipped, alsoKept), "v1") }

    BenchmarkSync.sync("https://s", store, fetchList, echoDetails(), noLog)

    assertEquals("[$kept,$skipped,$alsoKept]", store.readIndex())
    // What the catalog reads back, and so what the engine is handed, is that same text.
    assertEquals(listOf(kept, alsoKept), BenchmarkSync.storedDefinitions(store).map { it.sourceJson })
  }

  @Test
  fun aNotModifiedListReFiltersTheCachedIndex() = runBlocking {
    // A cached index written by an older build can hold an entry the mirror refuses. A 304 re-runs the filter over it, so its id is not fetched.
    val store = InMemoryBenchmarkStore()
    val stale =
      """{"benchmark_id":"decode_throughput_512_0","benchmark_type":"decode_throughput","parameter_prefill_tokens":512,"parameter_decode_tokens":0}"""
    store.writeIndex(listBody(def("decode_throughput_256_100", 256, 100), stale))
    store.writeSyncState(BenchmarkSync.SyncState(2, "prev-etag", emptyMap()).toJson().toString())
    val fetched = mutableListOf<String>()
    val fetchDetail = BenchmarkSync.DetailFetcher { _, id, _ -> ok(def(id, 1, 1), "d1").also { fetched += id } }

    val errorLines = mutableListOf<String>()
    val count = BenchmarkSync.sync("https://s", store, { _, _ -> notModified("prev-etag") }, fetchDetail, noLog, { errorLines += it })

    assertEquals(1, count)
    assertEquals(listOf("decode_throughput_256_100"), fetched)
    assertTrue(errorLines.any { it.contains("decode_throughput_512_0") })
  }

  @Test
  fun skipMessagesEscapeServerStrings() = runBlocking {
    // The id and type are the server's strings: a newline in either must not forge a second log line.
    val store = InMemoryBenchmarkStore()
    val infoLines = mutableListOf<String>()
    val evil = "{\"benchmark_id\":\"tele\\nport_1\",\"benchmark_type\":\"tele\\nport\"}"
    val fetchList = BenchmarkSync.ListFetcher { _, _ -> ok(listBody(evil), "v1") }

    BenchmarkSync.sync("https://s", store, fetchList, echoDetails(), { infoLines += it }, {})

    val skip = infoLines.single { it.contains("unrecognized benchmark_type") }
    assertFalse("a server string forged a log line: $skip", skip.contains('\n'))
    assertTrue("expected the escaped form, got $skip", skip.contains("tele\\nport"))
  }

  @Test
  fun aDetailThatIsNotAnObjectIsASchemaMismatchNotAQuietSkip() = runBlocking {
    // A detail endpoint answering garbage or an array disagrees about a shape both sides implement:
    // it rides the error sink as a schema mismatch, and the body is dropped without its ETag.
    for (bad in listOf("not json", "[1,2]")) {
      val store = InMemoryBenchmarkStore()
      val infoLines = mutableListOf<String>()
      val errorLines = mutableListOf<String>()
      val id = "decode_throughput_100_100"
      val fetchList = BenchmarkSync.ListFetcher { _, _ -> ok(listBody(def(id, 100, 100)), "v1") }
      val fetchDetail = BenchmarkSync.DetailFetcher { _, _, _ -> ok(bad, "d1") }

      val count = BenchmarkSync.sync("https://s", store, fetchList, fetchDetail, { infoLines += it }, { errorLines += it })

      assertEquals(1, count)
      assertNull(store.readDetail(id))
      assertTrue("expected a schema-mismatch error for '$bad', got $errorLines", errorLines.any { it.contains("schema mismatch") })
      assertTrue("a malformed detail must not be a quiet skip, got $infoLines", infoLines.none { it.contains("skipping detail") })
    }
  }

  @Test
  fun aListEntryThatIsNotAnObjectIsASchemaMismatch() = runBlocking {
    // A wrong-kind entry disagrees about the list shape: it rides the error sink, and the valid rows still sync.
    val store = InMemoryBenchmarkStore()
    val errorLines = mutableListOf<String>()
    val fetchList = BenchmarkSync.ListFetcher { _, _ -> ok(listBody("1", def("decode_throughput_100_100", 100, 100)), "v1") }

    val count = BenchmarkSync.sync("https://s", store, fetchList, echoDetails(), noLog, { errorLines += it })

    assertEquals(1, count)
    assertTrue("expected a schema-mismatch error, got $errorLines", errorLines.any { it.contains("not a JSON object") })
  }

  @Test
  fun aCancelledDetailFetchCancelsTheSync() {
    // Cancellation is not a per-id failure: it must reach the caller, not be logged and counted.
    val store = InMemoryBenchmarkStore()
    val id = "decode_throughput_100_100"
    val fetchList = BenchmarkSync.ListFetcher { _, _ -> ok(listBody(def(id, 100, 100)), "v1") }
    val fetchDetail = BenchmarkSync.DetailFetcher { _, _, _ -> throw CancellationException("cancelled") }

    assertThrows(CancellationException::class.java) { runBlocking { BenchmarkSync.sync("https://s", store, fetchList, fetchDetail, noLog, noLog) } }
    assertNull("a cancelled sync writes no sync state", store.readSyncState())
  }

  @Test
  fun anUnreadableStoreReadsAsNeverSynced() = runBlocking {
    // A store whose reads throw (a torn or unreadable file) must not crash the catalog load or the sync.
    val throwing =
      object : BenchmarkStore {
        override fun readIndex(): String? = error("unreadable")

        override fun writeIndex(json: String) = Unit

        override fun readDetail(id: String): String? = error("unreadable")

        override fun writeDetail(id: String, json: String) = Unit

        override fun pruneDetails(keeping: Collection<String>) = Unit

        override fun readSyncState(): String? = error("unreadable")

        override fun writeSyncState(json: String) = Unit

        override fun readLocal(id: String): String? = null

        override fun writeLocal(id: String, json: String) = Unit

        override fun readLocalAll(): List<String> = error("unreadable")

        override fun clearRemote() = Unit
      }

    assertTrue(BenchmarkSync.storedDefinitions(throwing).isEmpty())
    val id1 = "decode_throughput_100_100"
    val id2 = "decode_throughput_256_100"
    val fetchList =
      BenchmarkSync.ListFetcher { _, ifNoneMatch ->
        assertNull("an unreadable sync state sends no list ETag", ifNoneMatch)
        ok(listBody(def(id1, 100, 100), def(id2, 256, 100)), "v1")
      }
    // The 304 detail arm and the failure arm both consult the cached body; neither may abort the sync.
    val fetchDetail = BenchmarkSync.DetailFetcher { _, id, _ -> if (id == id1) notModified("d1") else error("boom") }

    assertEquals(2, BenchmarkSync.sync("https://s", throwing, fetchList, fetchDetail, noLog, noLog))
  }

  @Test
  fun aDuplicatedListRowIsFetchedOnce() = runBlocking {
    val store = InMemoryBenchmarkStore()
    val fetched = mutableListOf<String>()
    val entry = def("decode_throughput_100_100", 100, 100)
    val fetchList = BenchmarkSync.ListFetcher { _, _ -> ok(listBody(entry, entry), "v1") }
    val fetchDetail = BenchmarkSync.DetailFetcher { _, id, _ -> ok(def(id, 1, 1), "d1").also { fetched += id } }

    assertEquals(1, BenchmarkSync.sync("https://s", store, fetchList, fetchDetail, noLog, noLog))
    assertEquals(listOf("decode_throughput_100_100"), fetched)
  }

  @Test
  fun aFailedListFetchCarriesNoServerText() {
    // The fetch failure's message can embed the server's error body; the rethrow names only the exception kind.
    val store = InMemoryBenchmarkStore()
    val fetchList = BenchmarkSync.ListFetcher { _, _ -> throw IllegalStateException("HTTP 500\nforged line with a long body") }

    val thrown =
      assertThrows(IllegalStateException::class.java) {
        runBlocking { BenchmarkSync.sync("https://s", store, fetchList, echoDetails(), noLog, noLog) }
      }
    assertFalse(thrown.message!!.contains('\n'))
    assertFalse(thrown.message!!.contains("forged"))
  }

  @Test
  fun aFetchFailureIsLoggedEscaped() = runBlocking {
    // The per-id failure line escapes the message, which can carry the server's error body.
    val store = InMemoryBenchmarkStore()
    val infoLines = mutableListOf<String>()
    val id = "decode_throughput_100_100"
    val fetchList = BenchmarkSync.ListFetcher { _, _ -> ok(listBody(def(id, 100, 100)), "v1") }
    val fetchDetail = BenchmarkSync.DetailFetcher { _, _, _ -> throw IllegalStateException("HTTP 500\nforged") }

    BenchmarkSync.sync("https://s", store, fetchList, fetchDetail, { infoLines += it }, {})

    val failure = infoLines.single { it.contains("detail fetch failed") }
    assertFalse("a server string forged a log line: $failure", failure.contains('\n'))
    assertTrue("expected the escaped form, got $failure", failure.contains("forged"))
  }

  @Test
  fun aHangingDetailFetchCancelsTheSyncPromptly() = runBlocking {
    // A fetcher that never answers must not hold the sync (or the mutex) once the caller cancels.
    val store = InMemoryBenchmarkStore()
    val id = "decode_throughput_100_100"
    val detailEntered = kotlinx.coroutines.CompletableDeferred<Unit>()
    val fetchList = BenchmarkSync.ListFetcher { _, _ -> ok(listBody(def(id, 100, 100)), "v1") }
    val fetchDetail =
      BenchmarkSync.DetailFetcher { _, _, _ ->
        detailEntered.complete(Unit)
        kotlinx.coroutines.awaitCancellation()
      }

    val scope = CoroutineScope(Dispatchers.Default + Job())
    try {
      val syncing = scope.async { BenchmarkSync.sync("https://s", store, fetchList, fetchDetail, noLog, noLog) }
      kotlinx.coroutines.withTimeout(10_000) { detailEntered.await() }
      syncing.cancel()
      val outcome = runCatching { withTimeoutOrNull(10_000) { syncing.await() } }

      val error = outcome.exceptionOrNull()
      assertTrue("expected cancellation, got $outcome", error is CancellationException && error !is TimeoutCancellationException)
      assertNull("a cancelled sync writes no sync state", store.readSyncState())
    } finally {
      scope.cancel()
    }
  }

  @Test
  fun concurrentSyncsRunOneAtATime() = runBlocking {
    // Two triggers share one store: a second sync waits for the first instead of interleaving its writes with it.
    val store = InMemoryBenchmarkStore()
    val active = java.util.concurrent.atomic.AtomicInteger(0)
    val maxActive = java.util.concurrent.atomic.AtomicInteger(0)
    val fetchList =
      BenchmarkSync.ListFetcher { _, _ ->
        val now = active.incrementAndGet()
        maxActive.updateAndGet { maxOf(it, now) }
        delay(150)
        active.decrementAndGet()
        ok(listBody(def("decode_throughput_100_100", 100, 100)), "v1")
      }

    val first = async { BenchmarkSync.sync("https://s", store, fetchList, echoDetails(), noLog, noLog) }
    val second = async { BenchmarkSync.sync("https://s", store, fetchList, echoDetails(), noLog, noLog) }

    assertEquals(1, first.await())
    assertEquals(1, second.await())
    assertEquals("syncs overlapped", 1, maxActive.get())
  }

  @Test
  fun aDeeplyNestedListFailsWithoutClobberingTheCachedCatalog() {
    // Nesting past serde's depth is refused before the tree parse, so no stack overflow and no clobber.
    val store = InMemoryBenchmarkStore()
    val cached = listBody(def("decode_throughput_256_100", 256, 100))
    store.writeIndex(cached)
    val nested = "[".repeat(300) + "]".repeat(300)
    val fetchList = BenchmarkSync.ListFetcher { _, _ -> ok(nested, "v2") }

    assertThrows(IllegalStateException::class.java) { runBlocking { BenchmarkSync.sync("https://s", store, fetchList, echoDetails(), noLog, noLog) } }
    assertEquals(cached, store.readIndex())
  }

  @Test
  fun standardBenchmarksRoundTripThroughFileBenchmarkStore() {
    val dir = kotlin.io.path.createTempDirectory("file-bench-store").toFile()
    try {
      val store = FileBenchmarkStore(dir)
      val seeded = StandardBenchmarks.seedStandardLocal(store)
      assertTrue(seeded.created > 0)
      val loaded = BenchmarkSync.storedDefinitions(store)
      assertEquals(seeded.created, loaded.size)
      val localIds = BenchmarkSync.localBenchmarkIds(store)
      assertEquals(loaded.map { it.benchmarkId.value }.toSet(), localIds)

      // Clear remote leaves local/ intact, and unsafe ids are ignored.
      store.writeIndex("[]")
      store.writeLocal("../escape", "{}")
      store.writeLocal("a/b", "{}")
      store.clearRemote()
      assertNull(store.readIndex())
      assertNull(store.readLocal("../escape"))
      assertNull(store.readLocal("a/b"))
      assertFalse(java.io.File(dir, "escape.json").exists())
      assertEquals(seeded.created, store.readLocalAll().size)
    } finally {
      dir.deleteRecursively()
    }
  }
}
