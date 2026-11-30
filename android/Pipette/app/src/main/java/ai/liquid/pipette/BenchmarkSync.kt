package ai.liquid.pipette

import ai.liquid.pipette.plantypes.PlanJson
import ai.liquid.pipette.plantypes.StrictJsonSyntax
import ai.liquid.pipette.plantypes.escapedQuoted
import android.util.Log
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.awaitAll
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.Semaphore
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.sync.withPermit
import kotlinx.coroutines.withContext
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import org.json.JSONObject

/**
 * Syncs the benchmark catalog from the management server into on-device storage, the Kotlin port of iOS `BenchmarkSync` (and the Rust client's
 * two-level conditional pull, `pipette-cli::client::sync::pull_remote_benchmarks`).
 *
 * **Two-level, ETag-conditional pull**
 * 1. **List**: `GET /benchmarks` (definitions only) with the list `ETag` as `If-None-Match`. The whole list is stored as the server sent it and
 *    filtered when it is read, so a `304` can never hand this build a list an older build filtered (#1756); a `304` reuses the cached index.
 * 2. **Per-id** — `GET /benchmarks/{id}` for each kept benchmark with its stored `ETag`, bounded-concurrent. Only the per-id response carries the
 *    eval `samples`, so each benchmark is fetched individually; a `304` keeps the cached detail.
 *
 * **Tolerant**: stores only entries the plan-types mirror decodes ([CatalogBenchmark.decode]), kept as the server sent them, and a per-id failure
 * never aborts the sync. The two ways an entry can fail are reported differently, per PIP-248: an unrecognized `benchmark_type` is routine version
 * skew and goes to [log], while a known type the mirror refuses (a missing parameter, an id outside the crate's grammar, a count out of range) means
 * server and client disagree about a shape both implement, and goes to [logError]. Neither is surfaced to the user.
 *
 * Storage goes through an injected [BenchmarkStore] (file-backed in production, in-memory in tests); the network goes through injected [ListFetcher]/
 * [DetailFetcher] closures, so the flow is unit-testable without a real server or filesystem.
 */
@Suppress("TooManyFunctions") // sync entry points, store lock, and catalog reads; splitting the object would scatter one lock across types
object BenchmarkSync {
  private const val TAG = "BenchmarkSync"

  /** Max concurrent per-id detail fetches, mirroring the iOS bounded pool. */
  private const val DETAIL_CONCURRENCY = 6

  /** Conditional `GET /benchmarks`. Defaults to [ManagementClient.fetchBenchmarks]; injectable so tests drive the flow without a real network. */
  fun interface ListFetcher {
    suspend fun fetch(serverUrl: String, ifNoneMatch: String?): ManagementClient.ConditionalGet
  }

  /** Conditional `GET /benchmarks/{id}`. Defaults to [ManagementClient.fetchBenchmark]. */
  fun interface DetailFetcher {
    suspend fun fetch(serverUrl: String, benchmarkId: String, ifNoneMatch: String?): ManagementClient.ConditionalGet
  }

  /** Serializes syncs: two triggers (launch, registration change) share one store, so their writes must never interleave. */
  private val syncMutex = Mutex()

  /**
   * Run [block] under the same lock [sync] takes, from a blocking caller. Headless reset and seeding mutate the store files directly, so without this
   * a background sync already in flight recreates what a reset reported cleared. Blocking entry point for the headless acts, which already run off
   * the gathering thread contract; suspend callers use [sync] itself.
   */
  fun <T> withStoreLockBlocking(block: () -> T): T = runBlocking { syncMutex.withLock { block() } }

  /** Persisted sync state: the list-level ETag plus a per-benchmark ETag map, mirroring the Rust `RemoteSyncState`. */
  data class SyncState(val benchmarkCount: Int, val benchmarksEtag: String?, val benchmarkEtags: Map<String, String>) {
    fun toJson(): JSONObject {
      val etags = JSONObject()
      benchmarkEtags.forEach { (id, etag) -> etags.put(id, etag) }
      return JSONObject().put("benchmark_count", benchmarkCount).put("benchmarks_etag", benchmarksEtag).put("benchmark_etags", etags)
    }

    companion object {
      fun fromJson(obj: JSONObject): SyncState {
        val etagsObj = obj.optJSONObject("benchmark_etags") ?: JSONObject()
        val etags = buildMap { etagsObj.keys().forEach { key -> put(key, etagsObj.getString(key)) } }
        return SyncState(
          benchmarkCount = obj.optInt("benchmark_count"),
          benchmarksEtag = obj.optNullableString("benchmarks_etag"),
          benchmarkEtags = etags,
        )
      }
    }
  }

  /**
   * Pull the catalog and persist it via [client]'s public benchmark endpoints; returns the number of stored (fully-parseable) benchmarks. The
   * production entry point — the trigger sites hold the app's [ManagementClient].
   */
  suspend fun sync(
    serverUrl: String,
    store: BenchmarkStore,
    client: ManagementClient,
    log: (String) -> Unit = { Log.i(TAG, it) },
    logError: (String) -> Unit = { Log.e(TAG, it) },
  ): Int = sync(serverUrl, store, ListFetcher(client::fetchBenchmarks), DetailFetcher(client::fetchBenchmark), log, logError)

  /**
   * Pull the catalog and persist it; returns the number of stored (fully-parseable) benchmarks. Fetchers are injected so tests drive the flow with
   * fakes; [log] is injectable so tests avoid the unmockable `android.util.Log`.
   */
  suspend fun sync(
    serverUrl: String,
    store: BenchmarkStore,
    fetchList: ListFetcher,
    fetchDetail: DetailFetcher,
    log: (String) -> Unit = { Log.i(TAG, it) },
    logError: (String) -> Unit = { Log.e(TAG, it) },
  ): Int = syncMutex.withLock { syncLocked(serverUrl, store, fetchList, fetchDetail, log, logError) }

  @Suppress("TooGenericExceptionCaught", "SwallowedException")
  private suspend fun syncLocked(
    serverUrl: String,
    store: BenchmarkStore,
    fetchList: ListFetcher,
    fetchDetail: DetailFetcher,
    log: (String) -> Unit,
    logError: (String) -> Unit,
  ): Int =
    withContext(Dispatchers.IO) {
      val prior = loadSyncState(store)

      // Level 1: list (definitions only), ETag-conditional. The whole list is stored as sent; the entries that fully parse drive the fetch.
      // A fetch failure is rethrown without its message or cause: the message can carry the server's error body into a caller's log.
      val list =
        try { // Rethrown sanitized below; an Error still propagates.
          fetchList.fetch(serverUrl, prior?.benchmarksEtag)
        } catch (error: CancellationException) {
          throw error
        } catch (fetchError: Exception) {
          error("benchmark list fetch failed: ${escapedQuoted(fetchError.javaClass.simpleName)}")
        }

      val ids: List<String>
      val listEtag: String?
      val listBody = list.body
      val named: List<String>
      if (listBody != null) {
        val kept = keepParseable(listBody, log, logError)
        store.writeIndex(listBody)
        ids = kept.ids
        named = kept.named
        listEtag = list.etag
        log("list modified: kept ${ids.size} definitions")
      } else {
        val kept =
          try {
            val cached = store.readIndex()
            if (cached == null) {
              log("list 304 but no cached index; dropping etag")
              null
            } else {
              keepParseable(cached, log, logError)
            }
          } catch (error: CancellationException) {
            throw error
          } catch (parseError: Exception) {
            logError("cached index unreadable on 304; dropping etag: ${escapedQuoted(parseError.javaClass.simpleName)}")
            null
          }
        if (kept == null) {
          store.writeSyncState(SyncState(prior?.benchmarkCount ?: 0, null, prior?.benchmarkEtags ?: emptyMap()).toJson().toString())
          return@withContext 0
        }
        ids = kept.ids
        named = kept.named
        listEtag = list.etag ?: prior?.benchmarksEtag
        log("list unchanged (304)")
      }

      // Drop detail files for benchmarks no longer in the catalog (the index self-prunes; the stored details don't). Every id the list names is kept,
      // a row this build skips included, as the CLI's prune keeps them.
      store.pruneDetails(named)

      // Level 2 — per-id detail (carries eval samples), ETag-conditional, bounded-concurrent. A 304 keeps the cached detail and its ETag; a detail
      // that doesn't parse (or errors) is skipped without aborting.
      val priorEtags = prior?.benchmarkEtags ?: emptyMap()
      val fetched = fetchDetails(ids, serverUrl, priorEtags, fetchDetail, store, log, logError)

      val newEtags = buildMap { fetched.forEach { (id, etag) -> if (etag != null) put(id, etag) } }
      store.writeSyncState(SyncState(ids.size, listEtag, newEtags).toJson().toString())

      log("synced ${ids.size} benchmarks")
      ids.size
    }

  // Any parse failure here means the cached index is unreadable, which reads as no catalog; an Error still propagates.
  /** The remote half of [storedDefinitions] alone, for counts that must not include local seeds. */
  @Suppress("TooGenericExceptionCaught", "SwallowedException")
  fun remoteDefinitions(store: BenchmarkStore): List<CatalogBenchmark> {
    val array =
      try {
        (store.readIndex() ?: store.readFallbackIndex())?.let { parseCheckedTree(it) as? JsonArray }
      } catch (error: Exception) {
        null
      }
    return array?.mapNotNull(CatalogBenchmark::decodeOrNull).orEmpty()
  }

  /**
   * Locally seeded ids that are actually local: an id the remote catalog also carries is remote, because the catalog is remote-wins and a job that
   * ran the remote definition must submit like any other remote result.
   */
  private fun decodeLocalDefinitions(store: BenchmarkStore): Pair<Int, List<CatalogBenchmark>> {
    val raw =
      try {
        store.readLocalAll()
      } catch (_: Exception) {
        emptyList()
      }
    val decoded = raw.mapNotNull { parseCheckedTree(it) }.mapNotNull(CatalogBenchmark::decodeOrNull)
    return raw.size to decoded
  }

  fun localBenchmarkIds(store: BenchmarkStore, log: (String) -> Unit = {}): Set<String> {
    val remoteIds = remoteDefinitions(store).map { it.benchmarkId.value }.toSet()
    val (rawCount, decoded) = decodeLocalDefinitions(store)
    // A seed that no longer decodes stops counting as local, so its cells can upload: say so, because the alternative is silent.
    val dropped = rawCount - decoded.size
    if (dropped > 0) log("localBenchmarkIds: $dropped local seed(s) did not decode and no longer count as local")
    return decoded.map { it.benchmarkId.value }.filter { it !in remoteIds }.toSet()
  }

  /**
   * The synced catalog's list entries the plan-types mirror decodes, each paired with its stored text, read from the whole list the server sent,
   * merged remote-wins with locally seeded definitions. Empty if nothing has been synced or seeded. Feeds [BenchmarkCatalog].
   */
  fun storedDefinitions(store: BenchmarkStore): List<CatalogBenchmark> {
    val remote = remoteDefinitions(store)
    val remoteIds = remote.map { it.benchmarkId.value }.toSet()
    val local = decodeLocalDefinitions(store).second.filter { it.benchmarkId.value !in remoteIds }
    return remote + local
  }

  /**
   * The full per-id benchmark detail (eval `samples` included), as raw JSON. `null` until that benchmark's detail has been synced or seeded locally.
   */
  fun storedBenchmark(id: String, store: BenchmarkStore): String? = store.readDetail(id) ?: store.readLocal(id)

  // MARK: - Tolerant filtering

  /** The ids of the rows the mirror decodes, which are fetched, and of every row the list names, which the prune keeps. */
  private data class Kept(val ids: List<String>, val named: List<String>)

  /**
   * The ids of the list entries the plan-types mirror decodes, in order, to drive the per-id fetch, and the id of every entry, for the prune. A
   * skipped entry is logged, never surfaced. The list itself is stored whole by the caller; [storedDefinitions] applies the same filter when it
   * reads.
   */
  private fun keepParseable(body: String, log: (String) -> Unit, logError: (String) -> Unit): Kept {
    // Fail on a malformed list rather than treating it as empty: writing an empty index here would clobber the last good catalog and prune every
    // cached detail. A valid empty array (`[]`) is a legitimate "server has no benchmarks" and is kept.
    val array = parseCheckedTree(body) as? JsonArray ?: error("benchmark list is not a JSON array")
    val ids = mutableListOf<String>()
    val named = mutableListOf<String>()
    for (element in array) {
      // A wrong-kind entry is a shape disagreement, not an absent one: it rides the error sink like a refused detail does.
      val entry =
        element as? JsonObject
          ?: run {
            logError("skipping a benchmark list entry that is not a JSON object: schema mismatch")
            continue
          }
      (entry["benchmark_id"] as? JsonPrimitive)?.takeIf { it.isString }?.let { named += it.content }
      when (val decoded = CatalogBenchmark.decode(entry)) {
        // A duplicated row is fetched once: two fetches of one id would write the same detail file at the same time.
        is CatalogBenchmark.Decoded.Kept -> if (decoded.benchmark.benchmarkId.value !in ids) ids += decoded.benchmark.benchmarkId.value
        is CatalogBenchmark.Decoded.UnknownType -> log(skipMessage(decoded))
        is CatalogBenchmark.Decoded.Refused -> logError(skipMessage(decoded))
      }
    }
    return Kept(ids, named)
  }

  // MARK: - Per-id fetch

  /**
   * Fetch every kept benchmark's detail with at most [DETAIL_CONCURRENCY] in flight. Each result is `(benchmarkId, etag?)`; a per-id failure returns
   * the prior ETag so the rest of the sync still completes.
   */
  private suspend fun fetchDetails(
    ids: List<String>,
    serverUrl: String,
    priorEtags: Map<String, String>,
    fetch: DetailFetcher,
    store: BenchmarkStore,
    log: (String) -> Unit,
    logError: (String) -> Unit,
  ): List<Pair<String, String?>> = coroutineScope {
    val gate = Semaphore(DETAIL_CONCURRENCY)
    ids.map { id -> async { gate.withPermit { fetchDetail(id, serverUrl, priorEtags[id], fetch, store, log, logError) } } }.awaitAll()
  }

  // Tolerance is the whole point: any per-id failure (network, malformed body, etc.) must keep the prior ETag and let the rest of the sync finish,
  // mirroring iOS. Cancellation is not a per-id failure and propagates.
  @Suppress("TooGenericExceptionCaught")
  private suspend fun fetchDetail(
    id: String,
    serverUrl: String,
    priorEtag: String?,
    fetch: DetailFetcher,
    store: BenchmarkStore,
    log: (String) -> Unit,
    logError: (String) -> Unit,
  ): Pair<String, String?> =
    try {
      val response = fetch.fetch(serverUrl, id, priorEtag)
      val body = response.body
      when {
        // 304 — reuse the cached detail, but only keep its ETag if the cached body still exists; otherwise drop it so the next sync sends no
        // If-None-Match and forces a fresh 200 (else a missing detail would never be re-fetched).
        body == null -> id to (response.etag ?: priorEtag).takeIf { detailExists(store, id) }
        else -> id to storeDetail(id, body, response.etag, store, log, logError)
      }
    } catch (error: CancellationException) {
      throw error
    } catch (error: Exception) {
      // The message can carry the server's error body, so it is escaped and capped like the id and type are.
      log("detail fetch failed for '$id': ${escapedQuoted(error.message ?: error.javaClass.simpleName)}")
      // Keep the prior ETag only if the cached body survives; else drop it so the next sync refetches from scratch.
      id to priorEtag.takeIf { detailExists(store, id) }
    }

  /**
   * Store a fetched detail only if it fully parses, returning its ETag. A mismatch drops the ETag so a corrected detail is re-fetched next time. The
   * detail is where an eval's `samples` arrive, so this is the arm that catches a sample payload the client can't read.
   */
  private fun storeDetail(
    id: String,
    body: String,
    etag: String?,
    store: BenchmarkStore,
    log: (String) -> Unit,
    logError: (String) -> Unit,
  ): String? {
    val detail = parseCheckedTree(body) as? JsonObject
    if (detail == null) {
      logError("skipping detail '$id': schema mismatch: detail is not a JSON object")
      return null
    }
    return when (val decoded = CatalogBenchmark.decode(detail)) {
      is CatalogBenchmark.Decoded.Kept -> {
        store.writeDetail(id, body)
        etag
      }
      is CatalogBenchmark.Decoded.UnknownType -> {
        log("skipping detail '$id': ${skipMessage(decoded)}")
        null
      }
      is CatalogBenchmark.Decoded.Refused -> {
        logError("skipping detail '$id': ${skipMessage(decoded)}")
        null
      }
    }
  }

  // MARK: - Helpers

  // An unreadable or malformed sync state reads as never synced, so the next pull is a full one; an Error still propagates.
  @Suppress("TooGenericExceptionCaught", "SwallowedException")
  private fun loadSyncState(store: BenchmarkStore): SyncState? {
    val data =
      try {
        store.readSyncState()
      } catch (error: Exception) {
        null
      } ?: return null
    return try {
      SyncState.fromJson(JSONObject(data))
    } catch (error: Exception) {
      null
    }
  }
}

/** Whether a cached detail body survives: an unreadable one counts as gone, so its ETag is dropped and the next sync refetches. */
@Suppress("TooGenericExceptionCaught", "SwallowedException")
private fun detailExists(store: BenchmarkStore, id: String): Boolean =
  try {
    store.readDetail(id) != null
  } catch (error: Exception) {
    false
  }

/** [body] checked as serde would read it and parsed to a tree, or null when it is not JSON serde accepts. */
@Suppress("TooGenericExceptionCaught", "SwallowedException")
private fun parseCheckedTree(body: String): JsonElement? =
  try {
    StrictJsonSyntax.check(body)
    PlanJson.parseToJsonElement(body)
  } catch (error: Exception) {
    null
  }

/**
 * The message for a skipped entry. Which sink it goes to is the caller's, and is the policy: an [CatalogBenchmark.Decoded.UnknownType] is routine
 * version skew and rides the info sink, while a [CatalogBenchmark.Decoded.Refused] means the server and this client disagree about a shape they both
 * implement and rides the error sink.
 */
private fun skipMessage(decoded: CatalogBenchmark.Decoded): String =
  when (decoded) {
    // The id and type are the server's strings, escaped and capped so they can neither forge a log line nor flood one.
    is CatalogBenchmark.Decoded.UnknownType ->
      "skipping ${escapedQuoted(decoded.benchmarkId)}: unrecognized benchmark_type ${escapedQuoted(decoded.type)}"
    is CatalogBenchmark.Decoded.Refused ->
      "skipping ${escapedQuoted(decoded.benchmarkId)} (${escapedQuoted(decoded.type)}): schema mismatch: ${decoded.detail}"
    is CatalogBenchmark.Decoded.Kept -> ""
  }
