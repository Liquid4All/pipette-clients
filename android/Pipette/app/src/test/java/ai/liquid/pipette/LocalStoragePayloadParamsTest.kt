package ai.liquid.pipette

import ai.liquid.pipette.plantypes.BenchmarkDefinition
import ai.liquid.pipette.plantypes.ContractTest
import ai.liquid.pipette.plantypes.PlanJson
import androidx.test.core.app.ApplicationProvider
import java.io.File
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.jsonObject
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config

/**
 * The two keys a success payload gained with the plan-types mirror: `benchmark_type`, the definition's wire tag, and `benchmark_params`, its
 * parameters as an object in the crate's untagged `declared_benchmark_params` form. Each runnable kind is written through the real
 * [LocalStorage.writePayload] from its contract fixture and compared with what `crates/pipette-contract/fixtures/params.json` records the crate
 * declaring for it, so the placement and spelling are the crate's rather than this client's reading of them.
 *
 * Also pins that the `device_*` identity keys, now encoded from the mirror's `DeviceInfo`, carry the probes' values unchanged.
 */
@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34], application = android.app.Application::class)
class LocalStoragePayloadParamsTest {
  private val context: android.content.Context by lazy { ApplicationProvider.getApplicationContext() }
  private val storage by lazy { LocalStorage(context) }

  private fun definition(fixture: String): BenchmarkDefinition =
    PlanJson.decodeFromString(BenchmarkDefinition.serializer(), ContractTest.fixtureText(fixture))

  private fun write(
    benchmark: BenchmarkDefinition?,
    mmprojPath: String? = null,
    modelRef: Model? = null,
    runtimeFlags: RuntimeFlagRef = FLAGS,
  ): JSONObject {
    val jobId = "job-params"
    val cellId = "cell-1"
    storage.writePayload(
      resultJson = JSONObject().put("decode_time_ms", 250.0).toString(),
      cellId = cellId,
      jobId = jobId,
      modelName = "LiquidAI/LFM2.5-350M-GGUF",
      modelPath = "/models/LiquidAI/LFM2.5-350M-GGUF/LFM2.5-350M-Q4_0.gguf",
      mmprojPath = mmprojPath,
      modelRef = modelRef,
      runtimeFlags = runtimeFlags,
      runtimeVersion = "b8683",
      runtimeCpuBackend = null,
      benchmarkType = benchmark?.benchmarkType ?: ai.liquid.pipette.plantypes.BenchmarkType.DECODE_THROUGHPUT,
      readinessPolicy = ReadinessPolicy(maxWaitSecs = 180L, skipThermal = false),
      benchmarkCpuAffinity = null,
      benchmark = benchmark,
    )
    return JSONObject(File(storage.ensureCellArtifactsDir(jobId, cellId), "payload.json").readText())
  }

  /** The fixture's declared pair from `params.json`, split as a submission carries it: the tag, and the fields without it. */
  private fun recorded(fixture: String): Pair<String, JsonObject> {
    val tagged = ContractTest.derived("params.json").jsonObject.getValue(fixture).jsonObject
    return (tagged.getValue("benchmark_type") as JsonPrimitive).content to JsonObject(tagged - "benchmark_type")
  }

  private fun assertDeclares(fixture: String, mmprojPath: String? = null) {
    val payload = write(definition(fixture), mmprojPath)
    val (type, params) = recorded(fixture)
    assertEquals("$fixture: benchmark_type", type, payload.getString("benchmark_type"))
    // An object, not a string: the crate's `declared_benchmark_params` writes the params inline.
    val written = PlanJson.parseToJsonElement(payload.getJSONObject("benchmark_params").toString())
    assertTrue("$fixture declares $written, where the crate declares $params", ContractTest.same(written, params))
    assertFalse("$fixture: the tag rides beside the params, never inside them", payload.getJSONObject("benchmark_params").has("benchmark_type"))
  }

  @Test fun prefillDeclaresTheCratesParams() = assertDeclares("benchmark/prefill_throughput.json")

  @Test fun decodeDeclaresTheCratesParams() = assertDeclares("benchmark/decode_throughput.json")

  @Test fun endToEndDeclaresTheCratesParams() = assertDeclares("benchmark/end_to_end_latency.json")

  @Test fun maxMemoryDeclaresTheCratesParams() = assertDeclares("benchmark/max_memory_usage.json")

  @Test
  fun vlThroughputDeclaresTheCratesParams() =
    assertDeclares("benchmark/vl_throughput.json", mmprojPath = "/models/LiquidAI/LFM2.5-350M-GGUF/mmproj-f16.gguf")

  /** Eval has a payload path even though the picker offers no eval cell: the resolved temperature and every pinned sampling knob are declared. */
  @Test
  fun evalDeclaresTheCratesParams() {
    assertDeclares("benchmark/eval.json")
    assertDeclares("benchmark/eval.pinned.json")
  }

  @Test
  fun vlmEvalDeclaresTheCratesParams() =
    assertDeclares("benchmark/vlm_eval.user.json", mmprojPath = "/models/LiquidAI/LFM2.5-350M-GGUF/mmproj-f16.gguf")

  /** A write with no definition declares nothing: both keys absent, never one alone, as the crate's undeclared submission is. */
  @Test
  fun anUndeclaredPayloadOmitsBothKeys() {
    val payload = write(null)
    assertFalse(payload.has("benchmark_type"))
    assertFalse(payload.has("benchmark_params"))
  }

  /**
   * The identity keys come from the mirror's `DeviceInfo` now, so this pins that they still carry exactly what the probes report, with the same JSON
   * types, and that the Android-only power keys still ride beside them.
   */
  @Test
  fun deviceKeysCarryTheProbedValues() {
    val payload = write(definition("benchmark/decode_throughput.json"))
    assertEquals(DeviceInfo.modelName(), payload.getString("device_name"))
    assertEquals(DeviceInfo.formFactor(context), payload.getString("device_form_factor"))
    assertEquals("Android", payload.getString("device_os_name"))
    assertEquals(DeviceInfo.osVersion(), payload.getString("device_os_version"))
    assertEquals(DeviceInfo.osBuild(), payload.optString("device_os_build").ifEmpty { null })
    assertEquals(DeviceInfo.osSecurityPatch(), payload.optString("device_os_security_patch").ifEmpty { null })
    assertEquals(DeviceInfo.chipModel(), payload.getString("device_chip_model"))
    assertEquals(DeviceInfo.ramBytes(context), payload.getLong("device_ram_bytes"))
    assertTrue("device_ram_bytes stays a JSON number", payload.get("device_ram_bytes") is Number)
    assertEquals(DeviceInfo.isPowerSaveMode(context), payload.getBoolean("device_power_save_mode"))
    listOf("device_gpu_model", "device_gpu_vram_bytes", "device_npu_model", "device_npu_vram_bytes").forEach {
      assertFalse("$it is omitted on a device with none", payload.has(it))
    }
  }

  /**
   * A knob the mirror's `u32` cannot hold still reaches the record as the engine was given it. The UI's GPU-layer field is signed, and llama.cpp
   * reads a negative as "all layers", so a `-1` is a real value, not a refusal.
   */
  @Test
  fun aNegativeGpuLayerCountIsReportedAsGiven() {
    val payload = write(definition("benchmark/decode_throughput.json"), runtimeFlags = FLAGS.copy(numberGpuLayers = -1))
    assertEquals("""{"ctx_size":4096,"load_mode":"none","n_ubatch":512,"number_gpu_layers":-1}""", payload.getString("runtime_flags"))
  }

  @Test
  fun pinnedModelRevisionReachesModelDescriptor() {
    val pinned =
      Model.GgufText(HfGgufText(HfRepo.parseReference("LiquidAI/LFM2.5-350M-GGUF@abc123def456"), GgufFilename.parse("LFM2.5-350M-Q4_0.gguf")))
    val payload = write(definition("benchmark/decode_throughput.json"), modelRef = pinned)
    assertTrue(payload.getString("model_descriptor").contains(""""revision":"abc123def456""""))
  }

  private companion object {
    val FLAGS = RuntimeFlagRef(numberGpuLayers = 99, ctxSize = 4096, nUbatch = 512, loadMode = LlamacppLoadMode.READ)
  }
}
