package ai.liquid.pipette.plantypes

import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable

// What the host is, the identity fields every benchmark submission carries: pipette-mgmt's `crates/pipette-plan-types/src/device.rs`,
// mirrored as iOS mirrors it in `ios/Pipette/Pipette/PlanTypes/Device.swift`. Shape and wire contract only, as upstream: detection is what fills the
// values, as the crate leaves it to `pipette_device::detect_device_info`.

/**
 * Physical form factor of the device running the benchmark: the crate's `DeviceFormFactor`, lowercase on the wire to match the management server.
 *
 * All six arms are ported though an Android device detects only a few of them: this is the server's taxonomy, not a capability claim, and narrowing
 * it would make the enum an Android invention rather than the crate's type.
 */
@Serializable
enum class DeviceFormFactor {
  @SerialName("phone") PHONE,
  @SerialName("tablet") TABLET,
  @SerialName("laptop") LAPTOP,
  @SerialName("desktop") DESKTOP,
  @SerialName("server") SERVER,
  @SerialName("embedded") EMBEDDED,
}

/**
 * Device metadata sent alongside every benchmark submission: the crate's `DeviceInfo`.
 *
 * Write-only here, as on iOS: this client detects a device and sends it, and never reads one back. So the fields the crate defaults on parse (for an
 * old payload) are required on construction instead. The strings are [NonEmptyTrimmedString], the type mgmt's upload (`SuccessInput`) reads them as,
 * where the crate's `DeviceInfo` holds the laxer `TrimmedString`: so a padded value from a detector is sent bare, and a blank one cannot be built at
 * all rather than being refused with a `400` after the run. A detector with nothing for an optional field leaves it null.
 *
 * The byte counts are [ULong], the crate's `u64`: a host's RAM or VRAM is past the `Int32` width [NonNegativeCount] holds. One past `i64::MAX`, the
 * upload's `ByteCount`, cannot be built. The GPU and NPU pairs stay null where the device reports none, and elide on encode; a `*_vram_bytes` without
 * its matching `*_model` cannot be built either, since mgmt's submission check refuses it with a `400`.
 */
@Serializable
data class DeviceInfo(
  @SerialName("device_name") val deviceName: NonEmptyTrimmedString,
  @SerialName("device_form_factor") val deviceFormFactor: DeviceFormFactor,
  @SerialName("device_os_name") val deviceOsName: NonEmptyTrimmedString,
  @SerialName("device_os_version") val deviceOsVersion: NonEmptyTrimmedString,
  /**
   * Precise OS build id, finer-grained than [deviceOsVersion] (`Build.VERSION.INCREMENTAL` here, as the Rust client reads
   * `ro.build.version.incremental`).
   */
  @SerialName("device_os_build") val deviceOsBuild: NonEmptyTrimmedString? = null,
  /** The security-patch level, `Build.VERSION.SECURITY_PATCH`: Android is the platform the crate added it for. */
  @SerialName("device_os_security_patch") val deviceOsSecurityPatch: NonEmptyTrimmedString? = null,
  /** The CPU architecture (`Build.SUPPORTED_ABIS.firstOrNull()`). The server derives the `arch:` flag from it. */
  @SerialName("device_cpu_arch") val deviceCpuArch: NonEmptyTrimmedString? = null,
  /** The OS family (`"Android"`). The server derives the `os_family:` flag from it. */
  @SerialName("device_os_family") val deviceOsFamily: NonEmptyTrimmedString? = null,
  @SerialName("device_chip_model") val deviceChipModel: NonEmptyTrimmedString,
  @SerialName("device_ram_bytes") val deviceRamBytes: @Serializable(StrictULong::class) ULong,
  @SerialName("device_gpu_model") val deviceGpuModel: NonEmptyTrimmedString? = null,
  @SerialName("device_gpu_vram_bytes") val deviceGpuVramBytes: @Serializable(StrictULong::class) ULong? = null,
  @SerialName("device_npu_model") val deviceNpuModel: NonEmptyTrimmedString? = null,
  @SerialName("device_npu_vram_bytes") val deviceNpuVramBytes: @Serializable(StrictULong::class) ULong? = null,
) {
  init {
    checkI64("device_ram_bytes", deviceRamBytes)
    deviceGpuVramBytes?.let { checkI64("device_gpu_vram_bytes", it) }
    deviceNpuVramBytes?.let { checkI64("device_npu_vram_bytes", it) }
    if (deviceGpuVramBytes != null && deviceGpuModel == null) throw VramWithoutModel("device_gpu_vram_bytes", "device_gpu_model")
    if (deviceNpuVramBytes != null && deviceNpuModel == null) throw VramWithoutModel("device_npu_vram_bytes", "device_npu_model")
  }
}

/**
 * mgmt's grouping of a failure (the mgmt repo's `docs/httpapi.md`, `failure_code`): the crate's `FailureCode` less `unspecified`, which a failure
 * body says by leaving the key out.
 */
@Serializable
enum class FailureCode(val wire: String) {
  @SerialName("out_of_memory") OUT_OF_MEMORY("out_of_memory"),
  @SerialName("attempt_timeout") ATTEMPT_TIMEOUT("attempt_timeout"),
  @SerialName("runtime_error") RUNTIME_ERROR("runtime_error"),
  @SerialName("device_error") DEVICE_ERROR("device_error"),
  @SerialName("device_not_ready") DEVICE_NOT_READY("device_not_ready"),
  @SerialName("harness_error") HARNESS_ERROR("harness_error");

  override fun toString(): String = wire
}

/** A VRAM size with no model beside it: mgmt's `GpuVramRequiresGpuModel` and `NpuVramRequiresNpuModel`, worded as it words them. */
class VramWithoutModel(vram: String, model: String) : ModelError("$vram requires $model")

/** Refuses a `u64` past `i64::MAX`, the width mgmt's upload reads a count or a byte size in, so a value it would refuse is never built. */
internal fun checkI64(field: String, value: ULong) {
  if (value > I64_MAX) throw ModelError.OutOfRange("$field must be at most $I64_MAX, got $value")
}

/** `i64::MAX` as a [ULong], spelled out: the compiler cannot fold `Long.MAX_VALUE.toULong()`. */
private const val I64_MAX: ULong = 9_223_372_036_854_775_807uL
