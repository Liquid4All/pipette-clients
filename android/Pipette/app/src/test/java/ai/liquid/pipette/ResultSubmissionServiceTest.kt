package ai.liquid.pipette

import ai.liquid.pipette.plantypes.BenchmarkType
import androidx.test.core.app.ApplicationProvider
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config

/** The local-seed contract of [ResultSubmissionService]: locally seeded results never leave the device. */
@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34], application = android.app.Application::class)
class ResultSubmissionServiceTest {

  private fun batchService(sender: (String, String, org.json.JSONArray) -> String): Pair<ResultSubmissionService, JobManifest> {
    storage.deleteJob("job-batch")
    val manifest =
      JobManifest(
        jobId = "job-batch",
        nGpuLayers = 99,
        contextSize = 4096,
        status = JobStatus.COMPLETED,
        cells =
          mutableListOf(
            JobCell(
              cellId = "cell-0",
              benchmarkId = "bench",
              benchmarkType = BenchmarkType.DECODE_THROUGHPUT.wire,
              modelPath = "/models/model.gguf",
              modelName = "model",
              runStatus = CellRunStatus.COMPLETED,
            ),
            JobCell(
              cellId = "cell-1",
              benchmarkId = "bench",
              benchmarkType = BenchmarkType.DECODE_THROUGHPUT.wire,
              modelPath = "/models/model.gguf",
              modelName = "model",
              runStatus = CellRunStatus.COMPLETED,
            ),
          ),
      )
    storage.saveRegistration(registration())
    storage.saveJobManifest(manifest)
    manifest.cells.forEachIndexed { index, cell ->
      val dir = storage.cellArtifactsDir(manifest.jobId, cell.cellId)
      dir.mkdirs()
      java.io.File(dir, "payload.json").writeText("""{"cell":$index}""")
    }
    val service =
      ResultSubmissionService(
        storage,
        ManagementClient(Secrets(ApplicationProvider.getApplicationContext())),
        localBenchmarkIds = { emptySet() },
        batchSender = sender,
      )
    return service to manifest
  }

  @Test
  fun batchResponseWithDuplicateIndexRefusesThoseResults() {
    val (service, manifest) = batchService { _, _, _ -> """{"results":[{"index":0,"job_id":"j1"},{"index":0,"job_id":"j2"}]}""" }
    val outcome = service.submit(manifest, registration())
    assertEquals(1, outcome.submitted)
    assertTrue(outcome.errors.any { it.contains("duplicate response index") })
    assertTrue(outcome.errors.any { it.contains("omitted") })
    assertEquals("j1", storage.loadSubmission(manifest.jobId, "cell-0")?.serverJobId)
    assertEquals(null, storage.loadSubmission(manifest.jobId, "cell-1"))
  }

  @Test
  fun batchResponseWithExtraResultIsReported() {
    val (service, manifest) = batchService { _, _, _ -> """{"results":[{"index":0,"job_id":"j1"},{"index":5,"job_id":"jx"}]}""" }
    val outcome = service.submit(manifest, registration())
    assertTrue(outcome.errors.any { it.contains("invalid response index") })
    assertTrue(outcome.errors.any { it.contains("omitted") })
  }

  @Test
  fun batchResponseWithBlankJobIdIsNotAnAcceptance() {
    val (service, manifest) = batchService { _, _, _ -> """{"results":[{"index":0,"job_id":"  "},{"index":1,"job_id":"srv-1"}]}""" }
    val outcome = service.submit(manifest, registration())
    assertEquals(1, outcome.submitted)
    assertTrue(outcome.errors.any { it.contains("missing job_id") })
    assertEquals(null, storage.loadSubmission(manifest.jobId, "cell-0"))
    assertEquals("srv-1", storage.loadSubmission(manifest.jobId, "cell-1")?.serverJobId)
  }

  @Test
  fun singleCellBlankJobIdIsRefusedAndAStoredBlankIsNotAdopted() {
    val (_, manifest) = batchService { _, _, _ -> """{"results":[]}""" }
    val blankService =
      ResultSubmissionService(
        storage,
        ManagementClient(Secrets(ApplicationProvider.getApplicationContext())),
        localBenchmarkIds = { emptySet() },
        cellSender = { _, _, _ -> """{"job_id":"  "}""" },
      )
    val refused = blankService.submitCell(manifest.jobId, "cell-0", registration())
    assertEquals("failed", refused?.status)
    assertTrue(refused!!.errors.any { it.contains("missing job_id") })

    // A stored record claiming submitted under a blank id is not an acknowledgement: the cell submits for real.
    storage.saveSubmission(CellSubmissionRecord("submitted", " ", null, emptyList()), manifest.jobId, "cell-1")
    val srvService =
      ResultSubmissionService(
        storage,
        ManagementClient(Secrets(ApplicationProvider.getApplicationContext())),
        localBenchmarkIds = { emptySet() },
        cellSender = { _, _, _ -> """{"job_id":"srv-9"}""" },
      )
    val submitted = srvService.submitCell(manifest.jobId, "cell-1", registration())
    assertEquals("submitted", submitted?.status)
    assertEquals("srv-9", submitted?.serverJobId)
  }

  @Test
  fun batchSaveFailuresAreContainedAndDecidedCellsSurviveAMalformedElement() {
    val manifest =
      JobManifest(
        jobId = "job-unsavable",
        nGpuLayers = 99,
        contextSize = 4096,
        status = JobStatus.COMPLETED,
        cells =
          mutableListOf(
            JobCell(
              cellId = "cell-0",
              benchmarkId = "bench",
              benchmarkType = BenchmarkType.DECODE_THROUGHPUT.wire,
              modelPath = "/models/model.gguf",
              modelName = "model",
              runStatus = CellRunStatus.COMPLETED,
            ),
            JobCell(
              cellId = "cell-1",
              benchmarkId = "bench",
              benchmarkType = BenchmarkType.DECODE_THROUGHPUT.wire,
              modelPath = "/models/model.gguf",
              modelName = "model",
              runStatus = CellRunStatus.COMPLETED,
            ),
          ),
      )
    storage.saveRegistration(registration())
    storage.saveJobManifest(manifest)
    manifest.cells.forEachIndexed { index, cell ->
      val dir = storage.cellArtifactsDir(manifest.jobId, cell.cellId)
      dir.mkdirs()
      java.io.File(dir, "payload.json").writeText("""{"cell":$index}""")
      // A directory where the record belongs makes every record save throw.
      java.io.File(dir, "submission.json").mkdirs()
    }
    val service =
      ResultSubmissionService(
        storage,
        ManagementClient(Secrets(ApplicationProvider.getApplicationContext())),
        localBenchmarkIds = { emptySet() },
        batchSender = { _, _, _ -> """{"results":[{"index":0,"error":"server said no"},{"index":1,"job_id":"srv-1"}]}""" },
      )
    val outcome = service.submit(manifest, registration())
    assertEquals(1, outcome.submitted)
    assertTrue(outcome.errors.any { it.contains("server said no") })
    assertTrue(outcome.errors.any { it.contains("failure not recorded locally") })
    assertTrue(outcome.errors.any { it.contains("accepted upstream but not recorded locally") })
  }

  @Test
  fun anAcceptedCellWhoseSaveFailedIsNotRewrittenByTheBatchCatch() {
    val (service, manifest) = batchService { _, _, _ -> """{"results":[{"index":0,"job_id":"srv-0"},"oops"]}""" }
    // cell-0 accepts but its record cannot be saved, so only the in-memory decided set can protect it from the batch catch.
    java.io.File(storage.cellArtifactsDir(manifest.jobId, "cell-0"), "submission.json").mkdirs()
    val outcome = service.submit(manifest, registration())
    assertEquals(1, outcome.submitted)
    assertEquals(2, outcome.errors.size)
    assertTrue(outcome.errors.any { it.contains("accepted upstream but not recorded locally") })
    assertEquals("failed", storage.loadSubmission(manifest.jobId, "cell-1")?.status)
  }

  @Test
  fun nonStringJobIdsAreNotAcceptances() {
    val (batch, batchManifest) = batchService { _, _, _ -> """{"results":[{"index":0,"job_id":123},{"index":1,"job_id":true}]}""" }
    val batchOutcome = batch.submit(batchManifest, registration())
    assertEquals(0, batchOutcome.submitted)
    assertEquals(2, batchOutcome.errors.count { it.contains("missing job_id") })

    val cellService =
      ResultSubmissionService(
        storage,
        ManagementClient(Secrets(ApplicationProvider.getApplicationContext())),
        localBenchmarkIds = { emptySet() },
        cellSender = { _, _, _ -> """{"job_id":123}""" },
      )
    val cell = cellService.submitCell(batchManifest.jobId, "cell-0", registration())
    assertEquals("failed", cell?.status)
    assertTrue(cell!!.errors.any { it.contains("missing job_id") })

    // A stored submission.json carrying a numeric or boolean server_job_id is not treated as an acknowledgement on disk either.
    storage.cellSubmissionFile(batchManifest.jobId, "cell-0").writeText("""{"status":"submitted","server_job_id":123,"errors":[]}""")
    storage.cellSubmissionFile(batchManifest.jobId, "cell-1").writeText("""{"status":"submitted","server_job_id":true,"errors":[]}""")
    assertEquals(null, storage.loadSubmission(batchManifest.jobId, "cell-0")?.serverJobId)
    assertEquals(null, storage.loadSubmission(batchManifest.jobId, "cell-1")?.serverJobId)
    val reuploaded =
      ResultSubmissionService(
          storage,
          ManagementClient(Secrets(ApplicationProvider.getApplicationContext())),
          localBenchmarkIds = { emptySet() },
          cellSender = { _, _, _ -> """{"job_id":"srv-real"}""" },
        )
        .submitCell(batchManifest.jobId, "cell-0", registration())
    assertEquals("srv-real", reuploaded?.serverJobId)
  }

  @Test
  fun decidedErrorAndBlankCellsSurviveAMalformedTail() {
    val (errorService, errorManifest) = batchService { _, _, _ -> """{"results":[{"index":0,"error":"server said no"},"oops"]}""" }
    val errorOutcome = errorService.submit(errorManifest, registration())
    assertEquals(2, errorOutcome.errors.size)
    assertEquals(listOf("server said no"), storage.loadSubmission(errorManifest.jobId, "cell-0")?.errors)
    assertEquals("failed", storage.loadSubmission(errorManifest.jobId, "cell-1")?.status)

    val (blankService, blankManifest) = batchService { _, _, _ -> """{"results":[{"index":0},"oops"]}""" }
    val blankOutcome = blankService.submit(blankManifest, registration())
    assertEquals(2, blankOutcome.errors.size)
    assertTrue(blankOutcome.errors.any { it.contains("missing job_id") })
    assertEquals(null, storage.loadSubmission(blankManifest.jobId, "cell-0"))
    assertEquals("failed", storage.loadSubmission(blankManifest.jobId, "cell-1")?.status)
  }

  @Test
  fun batchClobberKeepsCellAlreadyRecordedSubmitted() {
    // The second element is not an object, so parsing throws after the first cell was saved submitted: the first record survives.
    val (service, manifest) = batchService { _, _, _ -> """{"results":[{"index":0,"job_id":"srv-0"},"oops"]}""" }
    val outcome = service.submit(manifest, registration())
    assertEquals(1, outcome.submitted)
    assertEquals("submitted", storage.loadSubmission(manifest.jobId, "cell-0")?.status)
    assertEquals("srv-0", storage.loadSubmission(manifest.jobId, "cell-0")?.serverJobId)
    assertEquals("failed", storage.loadSubmission(manifest.jobId, "cell-1")?.status)
  }

  private val storage by lazy { LocalStorage(ApplicationProvider.getApplicationContext()) }

  private fun service(localIds: Set<String>) =
    ResultSubmissionService(
        storage,
        ManagementClient(Secrets(ApplicationProvider.getApplicationContext())),
        localBenchmarkIds = { localIds },
        batchSender = { _, _, _ -> error("unexpected batch upload") },
        cellSender = { _, _, _ -> error("unexpected cell upload") },
      )
      .also { storage.saveRegistration(registration()) }

  private fun registration() =
    RegistrationData(
      clientId = "ev1_a3f8c2d1",
      status = "approved",
      serverUrl = "https://pipette.liquid.ai",
      organization = "Liquid AI",
      contactEmail = "ops@liquid.ai",
      registeredAt = "2026-08-12T00:00:00Z",
    )

  @Test
  fun aLocallySeededCellRecordsAFailureAndUploadsNothing() {
    val cell =
      JobCell(
        cellId = "cell-1",
        benchmarkId = "local_1",
        benchmarkType = BenchmarkType.DECODE_THROUGHPUT.wire,
        modelPath = "/models/model.gguf",
        modelName = "model",
        runStatus = CellRunStatus.COMPLETED,
      )
    storage.saveJobManifest(
      JobManifest(jobId = "job-1", nGpuLayers = 99, contextSize = 4096, cells = mutableListOf(cell), status = JobStatus.COMPLETED)
    )
    storage.ensureCellArtifactsDir("job-1", "cell-1")
    storage.cellPayloadFile("job-1", "cell-1").writeText("{}")

    val record = service(setOf("local_1")).submitCell("job-1", "cell-1", registration())

    assertEquals("failed", record?.status)
    assertTrue(record!!.errors.single(), record.errors.single().contains("locally seeded"))
  }

  @Test
  fun anAcknowledgedLocalCellKeepsItsSubmittedRecord() {
    val cell =
      JobCell(
        cellId = "cell-1",
        benchmarkId = "local_1",
        benchmarkType = BenchmarkType.DECODE_THROUGHPUT.wire,
        modelPath = "/models/model.gguf",
        modelName = "model",
        runStatus = CellRunStatus.COMPLETED,
      )
    storage.saveJobManifest(
      JobManifest(jobId = "job-1", nGpuLayers = 99, contextSize = 4096, cells = mutableListOf(cell), status = JobStatus.COMPLETED)
    )
    storage.saveSubmission(CellSubmissionRecord.submitted("server-1"), "job-1", "cell-1")

    val record = service(setOf("local_1")).submitCell("job-1", "cell-1", registration())

    assertEquals("submitted", record?.status)
    assertEquals("server-1", record?.serverJobId)
  }

  @Test
  fun aCellWhoseManifestIsGoneStaysOnTheDevice() {
    val record = service(emptySet()).submitCell("job-gone", "cell-1", registration())

    assertEquals("failed", record?.status)
    assertTrue(record!!.errors.single(), record.errors.single().contains("cannot be shown to be a remote result"))
  }

  @Test
  fun theBatchSkipsLocalCellsAndAdoptsAnAcknowledgementFirst() {
    val local =
      JobCell(
        cellId = "cell-1",
        benchmarkId = "local_1",
        benchmarkType = BenchmarkType.DECODE_THROUGHPUT.wire,
        modelPath = "/models/model.gguf",
        modelName = "model",
        runStatus = CellRunStatus.COMPLETED,
      )
    val acked = local.copy(cellId = "cell-2")
    val manifest =
      JobManifest(jobId = "job-1", nGpuLayers = 99, contextSize = 4096, cells = mutableListOf(local, acked), status = JobStatus.COMPLETED)
    storage.saveRegistration(registration())
    storage.saveJobManifest(manifest)
    storage.ensureCellArtifactsDir("job-1", "cell-1")
    storage.cellPayloadFile("job-1", "cell-1").writeText("{}")
    storage.ensureCellArtifactsDir("job-1", "cell-2")
    storage.cellPayloadFile("job-1", "cell-2").writeText("{}")
    storage.saveSubmission(CellSubmissionRecord.submitted("server-9"), "job-1", "cell-2")

    val outcome = service(setOf("local_1")).submit(manifest, registration())

    // The local cell never enters a payload; the acknowledged cell counts as submitted from its record, not from a new upload.
    assertEquals(1, outcome.submitted)
    assertEquals(0, outcome.errors.size)
    assertEquals("server-9", storage.loadJobManifest("job-1")?.cells?.first { it.cellId == "cell-2" }?.serverJobId)
  }

  @Test
  fun serviceRechecksRefuseReplacedIdentityAndDeletedJobWithoutRecreatingManifest() {
    var batchCalls = 0
    val (service, manifest) =
      batchService { _, _, _ ->
        batchCalls += 1
        """{"results":[{"index":0,"job_id":"srv-0"}]}"""
      }
    val swapped = registration().copy(clientId = "ev1_ffffffff")
    val identityOutcome = service.submit(manifest, swapped)
    assertEquals(0, identityOutcome.submitted)
    assertEquals(0, batchCalls)
    assertTrue(identityOutcome.errors.single().contains("the identity changed after this invocation was accepted"))

    var cellCalls = 0
    val singleService =
      ResultSubmissionService(
        storage,
        ManagementClient(Secrets(ApplicationProvider.getApplicationContext())),
        localBenchmarkIds = { emptySet() },
        cellSender = { _, _, _ ->
          cellCalls += 1
          """{"job_id":"srv-0"}"""
        },
      )
    val cellIdentity = singleService.submitCell(manifest.jobId, "cell-0", swapped)
    assertEquals("failed", cellIdentity?.status)
    assertEquals(0, cellCalls)
    assertTrue(cellIdentity!!.errors.single().contains("the identity changed after this invocation was accepted"))
    assertEquals("failed", storage.loadSubmission(manifest.jobId, "cell-0")?.status)

    storage.deleteJob(manifest.jobId)
    val deletedOutcome = service.submit(manifest, registration())
    assertEquals(0, deletedOutcome.submitted)
    assertEquals(0, batchCalls)
    assertTrue(deletedOutcome.errors.single().contains("the job was deleted after this invocation was accepted"))
    assertTrue(!storage.jobDir(manifest.jobId).exists())

    // A delete landing mid-flight during the batch POST must not resurrect manifest.json or submission.json on disk.
    val (midDeleteService, midDeleteManifest) =
      batchService { _, _, _ ->
        storage.deleteJob("job-batch")
        """{"results":[{"index":0,"job_id":"srv-0"},{"index":1,"error":"rejected"}]}"""
      }
    val midDeleteOutcome = midDeleteService.submit(midDeleteManifest, registration())
    assertEquals(1, midDeleteOutcome.submitted)
    assertTrue(midDeleteOutcome.errors.any { it.contains("accepted upstream but not recorded locally: job was deleted") })
    assertTrue(midDeleteOutcome.errors.any { it.contains("failure not recorded locally: job was deleted") })
    assertTrue(!storage.jobDir(midDeleteManifest.jobId).exists())
  }

  @Test
  fun typedCatchArmsRethrowVmErrors() {
    val (errorBatchService, errorManifest) = batchService { _, _, _ -> throw AssertionError("vm fault") }
    val batchError = runCatching { errorBatchService.submit(errorManifest, registration()) }.exceptionOrNull()
    assertTrue(batchError is AssertionError)
    assertEquals(null, storage.loadSubmission(errorManifest.jobId, "cell-0"))

    val errorCellService =
      ResultSubmissionService(
        storage,
        ManagementClient(Secrets(ApplicationProvider.getApplicationContext())),
        localBenchmarkIds = { emptySet() },
        cellSender = { _, _, _ -> throw AssertionError("cell vm fault") },
      )
    val cellError = runCatching { errorCellService.submitCell(errorManifest.jobId, "cell-0", registration()) }.exceptionOrNull()
    assertTrue(cellError is AssertionError)
    assertEquals(null, storage.loadSubmission(errorManifest.jobId, "cell-0"))
  }

  @Test
  fun typedCatchArmsRestoreInterruptAndAbortRemainingBatches() {
    val (_, baseManifest) = batchService { _, _, _ -> """{"results":[]}""" }
    val cells =
      (0..1000)
        .map { idx ->
          JobCell(
            cellId = "c-$idx",
            benchmarkId = "bench",
            benchmarkType = BenchmarkType.DECODE_THROUGHPUT.wire,
            modelPath = "/models/model.gguf",
            modelName = "model",
            runStatus = CellRunStatus.COMPLETED,
          )
        }
        .toMutableList()
    val multiManifest = JobManifest(jobId = "job-multi", nGpuLayers = 99, contextSize = 4096, status = JobStatus.COMPLETED, cells = cells)
    storage.saveRegistration(registration())
    storage.saveJobManifest(multiManifest)
    cells.forEachIndexed { idx, cell ->
      storage.ensureCellArtifactsDir(multiManifest.jobId, cell.cellId)
      storage.cellPayloadFile(multiManifest.jobId, cell.cellId).writeText("""{"cell":$idx}""")
    }
    var batchCalls = 0
    val interruptBatchService =
      ResultSubmissionService(
        storage,
        ManagementClient(Secrets(ApplicationProvider.getApplicationContext())),
        localBenchmarkIds = { emptySet() },
        batchSender = { _, _, _ ->
          batchCalls += 1
          throw InterruptedException("stop batch")
        },
      )
    val outcome =
      try {
        val res = interruptBatchService.submit(multiManifest, registration())
        assertTrue(Thread.currentThread().isInterrupted)
        res
      } finally {
        Thread.interrupted()
      }
    assertEquals(1, batchCalls)
    assertEquals(0, outcome.submitted)
    assertEquals("failed", storage.loadSubmission(multiManifest.jobId, "c-0")?.status)
    assertEquals(null, storage.loadSubmission(multiManifest.jobId, "c-1000"))

    val interruptCellService =
      ResultSubmissionService(
        storage,
        ManagementClient(Secrets(ApplicationProvider.getApplicationContext())),
        localBenchmarkIds = { emptySet() },
        cellSender = { _, _, _ -> throw InterruptedException("stop cell") },
      )
    try {
      val cellRecord = interruptCellService.submitCell(baseManifest.jobId, "cell-0", registration())
      assertTrue(Thread.currentThread().isInterrupted)
      assertEquals("failed", cellRecord?.status)
    } finally {
      Thread.interrupted()
    }
  }

  @Test
  fun singleCellRefusalSavesAreContainedWhenRecordPathIsNotWritable() {
    val (_, manifest) = batchService { _, _, _ -> """{"results":[]}""" }
    manifest.cells.forEach { cell -> java.io.File(storage.cellArtifactsDir(manifest.jobId, cell.cellId), "submission.json").mkdirs() }
    java.io.File(storage.cellArtifactsDir("job-gone", "cell-0").apply { mkdirs() }, "submission.json").mkdirs()

    val gone = service(emptySet()).submitCell("job-gone", "cell-0", registration())
    assertEquals("failed", gone?.status)

    val local = service(setOf("bench")).submitCell(manifest.jobId, "cell-0", registration())
    assertEquals("failed", local?.status)

    val swapped = service(emptySet()).submitCell(manifest.jobId, "cell-0", registration().copy(clientId = "ev1_ffffffff"))
    assertEquals("failed", swapped?.status)

    val missingId =
      ResultSubmissionService(
          storage,
          ManagementClient(Secrets(ApplicationProvider.getApplicationContext())),
          localBenchmarkIds = { emptySet() },
          cellSender = { _, _, _ -> "{}" },
        )
        .submitCell(manifest.jobId, "cell-0", registration())
    assertEquals("failed", missingId?.status)

    val thrown =
      ResultSubmissionService(
          storage,
          ManagementClient(Secrets(ApplicationProvider.getApplicationContext())),
          localBenchmarkIds = { emptySet() },
          cellSender = { _, _, _ -> error("boom") },
        )
        .submitCell(manifest.jobId, "cell-0", registration())
    assertEquals("failed", thrown?.status)
  }

  @Test
  fun acknowledgementAdoptionDoesNotIncrementSubmittedWhenManifestSaveFails() {
    val (_, manifest) = batchService { _, _, _ -> """{"results":[]}""" }
    storage.saveSubmission(CellSubmissionRecord.submitted("srv-0"), manifest.jobId, "cell-0")
    val outcomes = mutableListOf<ResultSubmissionOutcome>()
    val failingSaveService =
      ResultSubmissionService(
        storage,
        ManagementClient(Secrets(ApplicationProvider.getApplicationContext())),
        localBenchmarkIds = {
          // Delete the manifest after the initial entry check so saveManifestPreservingUserEdits fails during adoption.
          storage.deleteJob(manifest.jobId)
          storage.saveSubmission(CellSubmissionRecord.submitted("srv-0"), manifest.jobId, "cell-0")
          emptySet()
        },
        batchSender = { _, _, _ -> error("unexpected batch upload") },
        cellSender = { _, _, _ -> error("unexpected cell upload") },
      )
    outcomes += failingSaveService.submit(manifest, registration())
    assertEquals(0, outcomes.single().submitted)
    assertEquals(1, outcomes.single().errors.size)
    assertTrue(outcomes.single().errors.single().contains("acknowledgement not recorded locally"))
  }

  @Test
  fun submitCellOnMissingJobDoesNotResurrectJobDirectory() {
    val missingJobId = "missing-job-${System.nanoTime()}"
    val record = service(emptySet()).submitCell(missingJobId, "cell-0", registration())
    assertEquals("failed", record?.status)
    assertFalse(storage.jobDir(missingJobId).exists())
  }
}
