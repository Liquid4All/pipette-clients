package ai.liquid.pipette

import ai.liquid.pipette.plantypes.DeviceFormFactor
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

/** [DeviceLabels.fromJson] normalizes with the rule its consumer (`deviceIdentity`) enforces. */
class DeviceLabelsTest {

  /** A name only the Rust whitespace set empties must not persist: the consumer would throw on it at the next payload write. */
  @Test
  fun aNameTheConsumerTrimsToEmptyReadsAsAbsent() {
    val labels = DeviceLabels.fromJson(JSONObject().put("device_name", "\u0085"))

    assertNull(labels.deviceName)
  }

  /** Padding the consumer trims is trimmed here too, so the stored value is the submitted one. */
  @Test
  fun aPaddedNameIsStoredTrimmed() {
    val labels = DeviceLabels.fromJson(JSONObject().put("device_name", "  Pixel 9  "))

    assertEquals("Pixel 9", labels.deviceName)
  }

  /** Form factor wire values normalize case and Rust whitespace, and round-trip through [DeviceLabels.toJson]. */
  @Test
  fun formFactorNormalizesAndRoundTripsThroughJson() {
    val parsed = DeviceLabels.fromJson(JSONObject().put("device_name", "Pixel 9").put("device_form_factor", "  Phone\u0085"))
    assertEquals(DeviceLabels(deviceName = "Pixel 9", deviceFormFactor = DeviceFormFactor.PHONE), parsed)
    assertEquals(parsed, DeviceLabels.fromJson(parsed.toJson()))
    assertNull(DeviceLabels.fromJson(JSONObject().put("device_form_factor", "toaster")).deviceFormFactor)
  }
}
