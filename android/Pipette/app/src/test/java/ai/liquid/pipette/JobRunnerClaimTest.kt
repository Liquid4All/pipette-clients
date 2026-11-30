package ai.liquid.pipette

import ai.liquid.pipette.fakes.FakeBenchmarkEngine
import ai.liquid.pipette.fakes.FakeJobStore
import ai.liquid.pipette.fakes.FakeReadinessGate
import ai.liquid.pipette.fakes.FakeResultSubmitter
import ai.liquid.pipette.fakes.InMemoryBenchmarkStore
import ai.liquid.pipette.fakes.JobRunnerFixtures.DECODE_ID
import ai.liquid.pipette.fakes.JobRunnerFixtures.DECODE_TYPE
import ai.liquid.pipette.fakes.JobRunnerFixtures.cell
import ai.liquid.pipette.plantypes.BenchmarkType
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import kotlin.concurrent.thread
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test

/** The run claim in [JobRunner] is atomic across caller threads: a second start while one run holds it is refused, never an overwrite. */
class JobRunnerClaimTest {
  @Test
  fun aSecondStartWhileRunningIsRefused() {
    val store = FakeJobStore()
    val engine = FakeBenchmarkEngine(resultJson = "{\"ok\":true}", commit = "abc123")
    val entered = CountDownLatch(1)
    val release = CountDownLatch(1)
    engine.onRun = {
      entered.countDown()
      release.await(15, TimeUnit.SECONDS)
      Unit
    }
    val executor = Executors.newSingleThreadExecutor()
    val runner =
      JobRunner(storage = store, engine = engine, submissionService = FakeResultSubmitter(), readiness = FakeReadinessGate(), executor = executor) {}
    val manifest =
      JobManifest(
        nGpuLayers = 99,
        contextSize = 4096,
        status = JobStatus.RUNNING,
        cells = mutableListOf(cell("/m/model.gguf", DECODE_ID, DECODE_TYPE)),
      )
    store.saveJobManifest(manifest)

    val starter = thread { runner.resume(manifest.jobId) }
    try {
      assertTrue("the first run never reached the engine", entered.await(15, TimeUnit.SECONDS))
      assertTrue(runner.isRunning())
      assertThrows(IllegalStateException::class.java) { runner.resume(manifest.jobId) }
    } finally {
      release.countDown()
      starter.join(15_000)
      executor.shutdown()
    }
    // The run finishes on the executor thread, after resume has returned on the starter thread.
    val deadline = System.currentTimeMillis() + 15_000
    while (runner.isRunning() && System.currentTimeMillis() < deadline) Thread.sleep(25)
    assertFalse(runner.isRunning())
  }

  @Test
  fun nonRunnableCatalogBenchmarkFailsBeforeRunningEngine() {
    val store = FakeJobStore()
    val engine = FakeBenchmarkEngine(resultJson = "{\"ok\":true}", commit = "abc123")
    val catalogStore =
      InMemoryBenchmarkStore().apply {
        writeIndex(
          """
          [{"benchmark_id":"vl_max_memory_224x336_t0_f2",
            "benchmark_type":"vl_max_memory",
            "parameter_image_height":336,
            "parameter_image_width":224,
            "parameter_num_images":2,
            "parameter_text_tokens":0}]
          """
            .trimIndent()
        )
      }
    BenchmarkCatalog.load(catalogStore)
    try {
      assertTrue(BenchmarkCatalog.byId("vl_max_memory_224x336_t0_f2") != null)
      val manifest =
        JobManifest(
          nGpuLayers = 99,
          contextSize = 4096,
          status = JobStatus.RUNNING,
          cells = mutableListOf(cell("/m/model.gguf", "vl_max_memory_224x336_t0_f2", BenchmarkType.VL_MAX_MEMORY.wire)),
        )
      store.saveJobManifest(manifest)

      JobRunner(
          storage = store,
          engine = engine,
          submissionService = FakeResultSubmitter(),
          readiness = FakeReadinessGate(),
          executor = { it.run() },
          onStateChanged = {},
        )
        .resume(manifest.jobId)

      val updated = store.loadJobManifest(manifest.jobId)!!
      assertEquals(CellRunStatus.FAILED, updated.cells[0].runStatus)
      assertTrue(updated.cells[0].errorMessage.orEmpty().contains("Unsupported benchmark type"))
      assertEquals(0, store.payloadWrites.size)
      assertTrue(engine.loads.isEmpty())
      assertTrue(engine.runs.isEmpty())
    } finally {
      BenchmarkCatalog.load(InMemoryBenchmarkStore())
    }
  }

  @Test
  fun concurrentRerunCellsWhileRunningLeavesManifestAndPayloadsIntact() {
    val store = FakeJobStore()
    val engine = FakeBenchmarkEngine(resultJson = "{\"ok\":true}", commit = "abc123")
    val entered = CountDownLatch(1)
    val release = CountDownLatch(1)
    engine.onRun = {
      entered.countDown()
      release.await(15, TimeUnit.SECONDS)
      Unit
    }
    val executor = Executors.newSingleThreadExecutor()
    val runner =
      JobRunner(storage = store, engine = engine, submissionService = FakeResultSubmitter(), readiness = FakeReadinessGate(), executor = executor) {}
    val runningManifest =
      JobManifest(
        nGpuLayers = 99,
        contextSize = 4096,
        status = JobStatus.RUNNING,
        cells = mutableListOf(cell("/m/model.gguf", DECODE_ID, DECODE_TYPE)),
      )
    val finishedCell = cell("/m/model.gguf", DECODE_ID, DECODE_TYPE).apply { runStatus = CellRunStatus.COMPLETED }
    val completedManifest = JobManifest(nGpuLayers = 99, contextSize = 4096, status = JobStatus.COMPLETED, cells = mutableListOf(finishedCell))
    store.saveJobManifest(runningManifest)
    store.saveJobManifest(completedManifest)

    val starter = thread { runner.resume(runningManifest.jobId) }
    try {
      assertTrue("the first run never reached the engine", entered.await(15, TimeUnit.SECONDS))
      assertThrows(IllegalStateException::class.java) { runner.rerunCells(completedManifest.jobId, setOf(finishedCell.cellId)) }
      assertTrue(store.clearedArtifacts.isEmpty())
      val persisted = store.loadJobManifest(completedManifest.jobId)!!
      assertEquals(JobStatus.COMPLETED, persisted.status)
      assertEquals(CellRunStatus.COMPLETED, persisted.cells[0].runStatus)
    } finally {
      release.countDown()
      starter.join(15_000)
      executor.shutdown()
      assertTrue("executor did not terminate", executor.awaitTermination(15, TimeUnit.SECONDS))
    }
  }

  @Test
  fun failedStartRollbackReleasesClaimForNextRun() {
    val store = FakeJobStore()
    val engine = FakeBenchmarkEngine(resultJson = "{\"ok\":true}", commit = "abc123")
    val runner =
      JobRunner(
        storage = store,
        engine = engine,
        submissionService = FakeResultSubmitter(),
        readiness = FakeReadinessGate(),
        executor = { it.run() },
      ) {}
    assertThrows(IllegalStateException::class.java) { runner.resume("missing-job") }
    assertFalse(runner.isRunning())

    val manifest =
      JobManifest(
        nGpuLayers = 99,
        contextSize = 4096,
        status = JobStatus.COMPLETED,
        cells = mutableListOf(cell("/m/model.gguf", DECODE_ID, DECODE_TYPE).apply { runStatus = CellRunStatus.COMPLETED }),
      )
    store.saveJobManifest(manifest)
    assertThrows(IllegalArgumentException::class.java) { runner.rerunCells(manifest.jobId, setOf("nonexistent-cell")) }
    assertFalse(runner.isRunning())

    val pausedManifest =
      JobManifest(
        nGpuLayers = 99,
        contextSize = 4096,
        status = JobStatus.PAUSED,
        cells = mutableListOf(cell("/m/model.gguf", DECODE_ID, DECODE_TYPE).apply { runStatus = CellRunStatus.CANCELLED }),
      )
    store.saveJobManifest(pausedManifest)
    val rejectingRunner =
      JobRunner(
        storage = store,
        engine = engine,
        submissionService = FakeResultSubmitter(),
        readiness = FakeReadinessGate(),
        executor = { throw java.util.concurrent.RejectedExecutionException("busy") },
      ) {}
    assertThrows(java.util.concurrent.RejectedExecutionException::class.java) { rejectingRunner.resume(pausedManifest.jobId) }
    assertFalse(rejectingRunner.isRunning())
    assertEquals(JobStatus.PAUSED, store.loadJobManifest(pausedManifest.jobId)!!.status)
  }
}
