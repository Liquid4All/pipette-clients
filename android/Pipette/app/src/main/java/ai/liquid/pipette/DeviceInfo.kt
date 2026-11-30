package ai.liquid.pipette

import ai.liquid.pipette.plantypes.DeviceFormFactor
import ai.liquid.pipette.plantypes.DeviceInfo as PlanDeviceInfo
import ai.liquid.pipette.plantypes.NonEmptyTrimmedString
import ai.liquid.pipette.plantypes.PlanJson
import android.app.ActivityManager
import android.content.Context
import android.os.BatteryManager
import android.os.Build
import android.os.PowerManager
import kotlinx.serialization.json.jsonPrimitive

/**
 * The identity fields every submission carries, as the mirror's [PlanDeviceInfo] (the crate's `DeviceInfo`), read from the [DeviceInfo] probes. The
 * power state and the cpuset diagnostics are not part of it: the crate keeps power in its own `PowerReading`, and the cpuset keys are Android's
 * alone.
 *
 * The mirror trims each string, as the crate's `NonEmptyTrimmedString` does. Every probe already returns what the platform reports, which carries no
 * padding on a real build (and [DeviceInfo.modelName] joins only non-blank parts), so the trimmed value is the probed one.
 */
fun deviceIdentity(context: Context, labels: DeviceLabels = DeviceLabels()): PlanDeviceInfo =
  PlanDeviceInfo(
    deviceName = NonEmptyTrimmedString.of(labels.deviceName ?: DeviceInfo.modelName()),
    deviceFormFactor = labels.deviceFormFactor ?: deviceFormFactor(context),
    deviceOsName = NonEmptyTrimmedString.of(DeviceInfo.OS_NAME),
    deviceOsVersion = NonEmptyTrimmedString.of(DeviceInfo.osVersion()),
    deviceOsBuild = DeviceInfo.osBuild()?.let(NonEmptyTrimmedString::of),
    deviceOsSecurityPatch = DeviceInfo.osSecurityPatch()?.let(NonEmptyTrimmedString::of),
    deviceCpuArch = DeviceInfo.cpuArch?.let(NonEmptyTrimmedString::of),
    deviceOsFamily = NonEmptyTrimmedString.of(DeviceInfo.OS_FAMILY),
    deviceChipModel = NonEmptyTrimmedString.of(DeviceInfo.chipModel()),
    deviceRamBytes = DeviceInfo.ramBytes(context).coerceAtLeast(0L).toULong(),
  )

/** A tablet at a smallest width of 600dp and up, Android's own tablet breakpoint; a phone below it. */
fun deviceFormFactor(context: Context): DeviceFormFactor =
  if (context.resources.configuration.smallestScreenWidthDp >= TABLET_MIN_WIDTH_DP) DeviceFormFactor.TABLET else DeviceFormFactor.PHONE

private const val TABLET_MIN_WIDTH_DP = 600

private fun String?.nonEmptyTrimmedOrNull(): String? = this?.let { runCatching { NonEmptyTrimmedString.of(it).value }.getOrNull() }

object DeviceInfo {

  fun modelName(): String =
    listOfNotNull(Build.MANUFACTURER.nonEmptyTrimmedOrNull(), Build.MODEL.nonEmptyTrimmedOrNull()).joinToString(" ").ifEmpty {
      Build.DEVICE.nonEmptyTrimmedOrNull() ?: "Android device"
    }

  fun chipModel(): String =
    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
      Build.SOC_MODEL.nonEmptyTrimmedOrNull() ?: Build.HARDWARE.nonEmptyTrimmedOrNull() ?: Build.BOARD.nonEmptyTrimmedOrNull() ?: "unknown"
    } else {
      Build.HARDWARE.nonEmptyTrimmedOrNull() ?: Build.BOARD.nonEmptyTrimmedOrNull() ?: "unknown"
    }

  /** [deviceFormFactor] in its wire spelling (`phone`, `tablet`), for the registration body, analytics and the settings screen. */
  fun formFactor(context: Context): String =
    PlanJson.encodeToJsonElement(DeviceFormFactor.serializer(), deviceFormFactor(context)).jsonPrimitive.content

  /**
   * The CPU architecture: the first application binary interface (ABI) in `Build.SUPPORTED_ABIS`, `arm64-v8a` on a phone and `x86_64` on most
   * emulators. The server maps it to the `arch:` flag. The value is null if the platform lists no ABI.
   */
  val cpuArch: String?
    get() = Build.SUPPORTED_ABIS.firstOrNull().nonEmptyTrimmedOrNull()

  /** The operating system (OS) name, sent as `device_os_name`. */
  const val OS_NAME = "Android"

  /** The operating system (OS) family. Android is its own family, so the family is the OS name. The server maps it to the `os_family:` flag. */
  const val OS_FAMILY = OS_NAME

  fun osVersion(): String = Build.VERSION.RELEASE.nonEmptyTrimmedOrNull() ?: Build.VERSION.SDK_INT.toString()

  /**
   * Precise OS build id (finer than [osVersion]), from `Build.VERSION.INCREMENTAL` — the internal source-control build number (OEM-specific, e.g.
   * `12621605`). Matches the Rust client's `ro.build.version.incremental`. Null if blank.
   */
  fun osBuild(): String? = Build.VERSION.INCREMENTAL.nonEmptyTrimmedOrNull()

  /**
   * OS security-patch level (e.g. `2025-06-01`), or null. `Build.VERSION.SECURITY_PATCH` (added in API 23) is always available at our minSdk 31, but
   * its value can be blank on some emulators/custom ROMs, hence blank -> null.
   */
  fun osSecurityPatch(): String? = Build.VERSION.SECURITY_PATCH.nonEmptyTrimmedOrNull()

  fun ramBytes(context: Context): Long {
    val manager = context.getSystemService(Context.ACTIVITY_SERVICE) as ActivityManager
    val info = ActivityManager.MemoryInfo()
    manager.getMemoryInfo(info)
    return info.totalMem
  }

  // Run-environment power state, captured with each result so on-battery runs
  // (where the PMIC can cap CPU clocks to avoid voltage sag — distinct from
  // thermal throttling) can be filtered/flagged after the fact. No permission
  // required for any of these.

  /** Battery charge percent (0–100), or null if the platform won't report it. */
  fun batteryLevel(context: Context): Int? {
    val manager = context.getSystemService(Context.BATTERY_SERVICE) as? BatteryManager ?: return null
    // BATTERY_PROPERTY_CAPACITY returns Integer.MIN_VALUE when unsupported.
    return manager.getIntProperty(BatteryManager.BATTERY_PROPERTY_CAPACITY).takeIf { it in 0..100 }
  }

  /**
   * Run-environment power state, or null if the platform won't report it. One of `charging` / `not_charging` / `plugged_in_not_charging` — the
   * `device_power_state` enum the management server expects. Distinguishes "plugged in and topping up" from "plugged in but holding" (full /
   * charge-limited), which a plain charging boolean can't: both remove the battery current-limiting that can throttle the SoC.
   */
  fun powerState(context: Context): String? {
    val manager = context.getSystemService(Context.BATTERY_SERVICE) as? BatteryManager ?: return null
    return when (manager.getIntProperty(BatteryManager.BATTERY_PROPERTY_STATUS)) {
      BatteryManager.BATTERY_STATUS_CHARGING -> "charging"
      BatteryManager.BATTERY_STATUS_DISCHARGING -> "not_charging"
      // FULL/NOT_CHARGING are reported while on external power but not
      // adding charge (battery full or charge-limited / maintenance).
      BatteryManager.BATTERY_STATUS_FULL,
      BatteryManager.BATTERY_STATUS_NOT_CHARGING -> "plugged_in_not_charging"
      // UNKNOWN or an unsupported gauge — report nothing rather than guess.
      else -> null
    }
  }

  /** Whether OS battery-saver / low-power mode is active (can lower CPU clocks). */
  fun isPowerSaveMode(context: Context): Boolean {
    val manager = context.getSystemService(Context.POWER_SERVICE) as? PowerManager ?: return false
    return manager.isPowerSaveMode
  }
}
