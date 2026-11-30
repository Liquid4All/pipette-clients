package ai.liquid.pipette.headless

import ai.liquid.pipette.Model
import ai.liquid.pipette.ModelProvisioning
import ai.liquid.pipette.ModelUri
import java.io.File
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

/**
 * The half of `models-pull` that runs after the invocation has ended.
 *
 * Every case here runs the work inline through [HeadlessPull.begin]'s `start` parameter, so the assertions are about what a fleet script would read
 * rather than about a thread finishing in time.
 */
class HeadlessPullTest {

  @get:Rule val temp = TemporaryFolder()

  private val coordinate = "gguf-text://repo=LiquidAI/LFM2.5-230M-GGUF&path=LFM2.5-230M-Q4_0.gguf"
  private val ref = (ModelUri.parse(coordinate) as ModelUri.Result.Ok).model
  private val lines = mutableListOf<String>()
  private val holds = mutableListOf<Boolean>()

  private fun provisioner(weights: Result<String>, mmproj: Result<String>? = null) =
    object : ModelProvisioning {
      override fun ensureWeights(ref: Model, onStatus: (String) -> Unit, isCancelled: () -> Boolean): Result<String> = weights

      override fun ensureMmproj(ref: Model, onStatus: (String) -> Unit, isCancelled: () -> Boolean): Result<String>? = mmproj
    }

  private fun begin(provisioning: ModelProvisioning) =
    HeadlessPull.begin(ref = ref, spelling = coordinate, provisioner = provisioning, hold = { holds += it }, log = { lines += it }, start = { it() })

  /** A real file on disk, so a FETCHED line can be checked against the bytes it claims. */
  private fun fileWith(bytes: ByteArray): String {
    val file = temp.newFile("pull-${java.util.UUID.randomUUID()}.gguf")
    file.writeBytes(bytes)
    return file.absolutePath
  }

  /** The completion line a script waits for, with the path and the size behind it. */
  @Test
  fun aCompletedFetchReportsThePathAndSize() {
    val path = fileWith(byteArrayOf(1, 2, 3))
    begin(provisioner(Result.success(path)))

    assertEquals(listOf("FETCHED model='$coordinate' path=$path bytes=3"), lines)
  }

  /** A vision pair reports both halves: weights alone would call a model that cannot load a success. */
  @Test
  fun aVisionPairReportsItsProjectorToo() {
    val weights = fileWith(byteArrayOf(1))
    val projector = fileWith(byteArrayOf(1, 2))
    begin(provisioner(Result.success(weights), mmproj = Result.success(projector)))

    assertEquals(2, lines.size)
    assertTrue(lines.last(), lines.last().startsWith("FETCHED mmproj path=$projector bytes=2"))
  }

  /** A path that holds no file is a failure, not a FETCHED line with zero bytes a script would read as ready. */
  @Test
  fun aMissingFileIsNotReportedAsFetched() {
    val missing = File(temp.newFolder("pull-missing"), "absent.gguf").absolutePath
    begin(provisioner(Result.success(missing)))

    assertEquals(1, lines.size)
    assertTrue(lines.single(), lines.single().startsWith("FAILED models-pull:"))
    assertTrue(lines.single(), lines.single().contains("missing weights"))
  }

  /** Weights that landed still report when the projector fails: the large half is the expensive one to re-fetch. */
  @Test
  fun aProjectorFailureKeepsTheWeightsLine() {
    val weights = fileWith(byteArrayOf(1, 2, 3, 4))
    begin(provisioner(Result.success(weights), mmproj = Result.failure(IllegalStateException("no projector"))))

    assertEquals(2, lines.size)
    assertTrue(lines.first(), lines.first().startsWith("FETCHED model="))
    assertTrue(lines.last(), lines.last().startsWith("FAILED models-pull mmproj:"))
  }

  /** A failed transfer says so, and carries the provisioner's own reason rather than a generic one. */
  @Test
  fun aFailedFetchIsReportedWithItsReason() {
    begin(provisioner(Result.failure(IllegalStateException("no network for 3600s"))))

    assertEquals(listOf("FAILED models-pull: no network for 3600s"), lines)
  }

  /**
   * The foreground hold is taken before the work and released after it, in that order.
   *
   * Held because the activity has already finished by then: without it the process has no foreground component while a download runs inside it, and
   * the platform is free to reclaim it mid-transfer.
   */
  @Test
  fun theForegroundHoldIsTakenAndReleased() {
    begin(provisioner(Result.success(fileWith(byteArrayOf(1)))))

    assertEquals(listOf(true, false), holds)
  }

  /** Released even when the fetch throws, so a failure cannot leave a permanent notification behind. */
  @Test
  fun theHoldIsReleasedWhenTheFetchThrows() {
    val throwing =
      object : ModelProvisioning {
        override fun ensureWeights(ref: Model, onStatus: (String) -> Unit, isCancelled: () -> Boolean): Result<String> = error("boom")

        override fun ensureMmproj(ref: Model, onStatus: (String) -> Unit, isCancelled: () -> Boolean): Result<String>? = null
      }

    begin(throwing)

    assertEquals(listOf(true, false), holds)
    assertEquals(listOf("FAILED models-pull: boom"), lines)
  }

  /** If the dispatcher fails before scheduling the work, the hold is immediately released. */
  @Test
  fun theHoldIsReleasedIfStartFails() {
    val throwingStart: (() -> Unit) -> Unit = { _ -> throw IllegalStateException("thread spawn failed") }
    var thrown: IllegalStateException? = null
    try {
      HeadlessPull.begin(
        ref = ref,
        spelling = coordinate,
        provisioner = provisioner(Result.success(fileWith(byteArrayOf(1)))),
        hold = { holds += it },
        log = { lines += it },
        start = throwingStart,
      )
    } catch (error: IllegalStateException) {
      thrown = error
    }

    assertNotNull(thrown)
    assertEquals(listOf(true, false), holds)
    begin(provisioner(Result.success(fileWith(byteArrayOf(1)))))
    assertTrue(lines.any { it.startsWith("FETCHED ") })
  }

  @Test
  fun duplicateInFlightPullIsRefusedWithoutTakingASecondHold() {
    var firstTask: (() -> Unit)? = null
    var acceptedCount = 0
    val firstAccepted =
      HeadlessPull.begin(
        ref = ref,
        spelling = coordinate,
        provisioner = provisioner(Result.success(fileWith(byteArrayOf(1)))),
        hold = { holds += it },
        log = { lines += it },
        start = { task -> firstTask = task },
        onAccepted = { acceptedCount += 1 },
      )
    assertTrue(firstAccepted)
    try {
      val secondAccepted =
        HeadlessPull.begin(
          ref = ref,
          spelling = coordinate,
          provisioner = provisioner(Result.success(fileWith(byteArrayOf(1)))),
          hold = { holds += it },
          log = { lines += it },
          start = { it() },
          onAccepted = { acceptedCount += 1 },
        )
      assertEquals(false, secondAccepted)
      assertEquals(1, acceptedCount)
      assertEquals(listOf(true), holds)
    } finally {
      firstTask?.invoke()
    }
    assertEquals(listOf(true, false), holds)
  }
}
