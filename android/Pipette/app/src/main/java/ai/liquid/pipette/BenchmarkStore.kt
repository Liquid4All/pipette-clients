package ai.liquid.pipette

import java.io.File
import java.nio.file.AtomicMoveNotSupportedException
import java.nio.file.Files
import java.nio.file.StandardCopyOption

/**
 * On-device persistence for the server-synced benchmark catalog, mirroring iOS's `BenchmarkStore` protocol. Kept as an interface so [BenchmarkSync]
 * is testable against an in-memory fake without touching the filesystem.
 *
 * Four pieces, matching the iOS and CLI on-disk layout since #1756:
 * - **index**: the list `GET /benchmarks` returned, every row as the server sent it, including rows this build skips. The picker reads it, keeping
 *   the rows the plan-types mirror decodes.
 * - **detail/<id>**: the per-id benchmark detail (carries eval `samples`), as the server sent it. One file per benchmark.
 * - **local/<id>**: locally seeded benchmark definitions, kept across remote catalog clears.
 * - **sync-state**: the ETag bookkeeping ([BenchmarkSync.SyncState]) that drives the next conditional pull.
 */
@Suppress("TooManyFunctions")
interface BenchmarkStore {
  fun readIndex(): String?

  /** Legacy pre-`state/` index fallback for reading an already-populated catalog before the first sync after upgrade. */
  fun readFallbackIndex(): String? = null

  fun writeIndex(json: String)

  fun readDetail(id: String): String?

  fun writeDetail(id: String, json: String)

  /** Delete detail files for ids no longer in the catalog (the index self-prunes; the details don't). */
  fun pruneDetails(keeping: Collection<String>)

  fun readSyncState(): String?

  fun writeSyncState(json: String)

  /** Read a locally seeded definition by [id], or null if absent. */
  fun readLocal(id: String): String?

  /** Write a locally seeded definition at [id]. */
  fun writeLocal(id: String, json: String)

  /** All locally seeded definitions as raw JSON strings, sorted by id. */
  fun readLocalAll(): List<String>

  /** Drop the synced remote index, details, and sync state, leaving local definitions intact. */
  fun clearRemote()
}

internal fun writeTextAtomically(file: File, text: String) {
  val parentDir = file.parentFile ?: File(".")
  parentDir.mkdirs()
  val tmpPath = Files.createTempFile(parentDir.toPath(), file.name, ".tmp")
  try {
    tmpPath.toFile().writeText(text)
    try {
      Files.move(tmpPath, file.toPath(), StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING)
    } catch (_: AtomicMoveNotSupportedException) {
      Files.move(tmpPath, file.toPath(), StandardCopyOption.REPLACE_EXISTING)
    }
  } finally {
    Files.deleteIfExists(tmpPath)
  }
}

/**
 * File-backed [BenchmarkStore] rooted at [dir] (in production, `filesDir/Pipette/benchmarks`). Layout:
 * ```
 * <dir>/state/index.json: the server's list, whole
 * <dir>/state/sync.json: sync state
 * <dir>/detail/<id>.json: per-id detail
 * ```
 *
 * Builds before this layout kept a filtered list at `<dir>/index.json` beside its ETag in `<dir>/sync.json`, so a `304` on that ETag would keep
 * handing back the rows that build could read and hide any a newer build can. This build never reads those two files, so its first sync is a full
 * pull; it leaves them for an older build installed over it. The details were always stored as the server sent them, and stay where they were.
 */
@Suppress("TooManyFunctions")
class FileBenchmarkStore(private val dir: File) : BenchmarkStore {
  private val stateDir: File
    get() = File(dir, "state")

  private val indexFile: File
    get() = File(stateDir, "index.json")

  private val legacyIndexFile: File
    get() = File(dir, "index.json")

  private val detailDir: File
    get() = File(dir, "detail")

  private val localDir: File
    get() = File(dir, "local")

  private val syncStateFile: File
    get() = File(stateDir, "sync.json")

  override fun readIndex(): String? = indexFile.takeIf { it.exists() }?.readText()

  override fun readFallbackIndex(): String? = legacyIndexFile.takeIf { it.exists() }?.readText()

  override fun writeIndex(json: String) {
    writeTextAtomically(indexFile, json)
  }

  override fun readDetail(id: String): String? = detailFile(id)?.takeIf { it.exists() }?.readText()

  override fun writeDetail(id: String, json: String) {
    val file = detailFile(id) ?: return
    writeTextAtomically(file, json)
  }

  override fun pruneDetails(keeping: Collection<String>) {
    val keep = keeping.mapNotNull { detailFile(it)?.name }.toSet()
    detailDir.listFiles { file -> file.isFile && file.name.endsWith(".json") }?.forEach { file -> if (file.name !in keep) file.delete() }
  }

  override fun readSyncState(): String? = syncStateFile.takeIf { it.exists() }?.readText()

  override fun writeSyncState(json: String) {
    writeTextAtomically(syncStateFile, json)
  }

  override fun readLocal(id: String): String? = localFile(id)?.takeIf { it.exists() }?.readText()

  override fun writeLocal(id: String, json: String) {
    val file = localFile(id) ?: return
    writeTextAtomically(file, json)
  }

  override fun readLocalAll(): List<String> =
    localDir
      .listFiles { file -> file.isFile && file.name.endsWith(".json") }
      ?.sortedBy { it.name }
      ?.map { runCatchingNonError { it.readText() }.getOrElse { "" } } ?: emptyList()

  override fun clearRemote() {
    stateDir.deleteRecursively()
    detailDir.deleteRecursively()
  }

  /**
   * The detail file for [id], or null if the id can't be a safe filename (contains a path separator or `..`). Benchmark ids are alphanumeric with
   * `_`/`x` in practice, but guard so a hostile/odd server id can't escape [detailDir].
   */
  private fun detailFile(id: String): File? = safeJsonFile(detailDir, id)

  private fun localFile(id: String): File? = safeJsonFile(localDir, id)

  private fun safeJsonFile(parent: File, id: String): File? {
    val unsafe = id.isBlank() || id in setOf(".", "..") || id.any { it == '/' || it == '\\' }
    return if (unsafe) null else File(parent, "$id.json")
  }
}
