package ai.liquid.pipette.llama

import ai.liquid.pipette.plantypes.BenchmarkEvalCompletion
import ai.liquid.pipette.plantypes.BenchmarkEvalCompletionStopReason
import ai.liquid.pipette.plantypes.ContractTest
import ai.liquid.pipette.plantypes.PlanJson
import kotlinx.serialization.json.Json
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * The rows an eval result's `completions` carries, built as the mirror's [BenchmarkEvalCompletion] and encoded through [PlanJson], held to
 * `crates/pipette-contract/fixtures/eval_completion/`: a completed sample writes no `failed` key, as the crate's `skip_serializing_if` leaves it out,
 * and a crashed one writes `failed: true` with its reason in `failed_reason` and `stop_detail`.
 */
class LlamaBenchmarkEvalCompletionTest {

  @Test
  fun aCompletedSampleEncodesWithoutFailedAsTheCrateWritesIt() {
    val eos = LlamaBenchmark.completedEvalSample("row-1#0", Generation("4", BenchmarkEvalCompletionStopReason.EOS, null, 2L))
    assertMatchesFixture("eval_completion/eos.json", eos)

    val truncated =
      LlamaBenchmark.completedEvalSample("row-1#1", Generation("The answer is", BenchmarkEvalCompletionStopReason.TRUNCATED, null, TRUNCATED_TOKENS))
    assertMatchesFixture("eval_completion/truncated.json", truncated)

    // The MCQ arm: unknown with its detail. The fixture has no token count (iOS's arm reports none); this engine counts its one token.
    val mcq =
      LlamaBenchmark.completedEvalSample(
        "row-2#0",
        Generation("B", BenchmarkEvalCompletionStopReason.UNKNOWN, "mcq arm (n_predict:1, grammar-constrained)", 1L),
      )
    assertMatchesFixture("eval_completion/unknown.json", mcq.copy(completionTokens = null))
    val row = encoded(mcq)
    assertFalse(row.has("failed"))
    assertEquals(1, row.getInt("completion_tokens"))
  }

  @Test
  fun aFailedSampleEncodesFailedTrueWithItsReason() {
    val failed = LlamaBenchmark.failedEvalSample("row-3#0", "Engine error: decode failed.")
    assertMatchesFixture("eval_completion/failure.json", failed)
    val row = encoded(failed)
    assertTrue(row.getBoolean("failed"))
    assertEquals("failure", row.getString("stop_reason"))
    assertFalse(row.has("completion_tokens"))
  }

  /** The array the result carries reads back, row for row, through the mirror. */
  @Test
  fun theCompletionsArrayDecodesBackThroughTheMirror() {
    val rows =
      listOf(
        LlamaBenchmark.completedEvalSample("row-1#0", Generation("4", BenchmarkEvalCompletionStopReason.EOS, null, 2L)),
        LlamaBenchmark.failedEvalSample("row-3#0", "Engine error: decode failed."),
      )
    val array = LlamaBenchmark.evalCompletionsJson(rows)
    assertEquals(rows.size, array.length())
    for (i in rows.indices) {
      assertEquals(rows[i], PlanJson.decodeFromString(BenchmarkEvalCompletion.serializer(), array.getJSONObject(i).toString()))
    }
  }

  private fun encoded(completion: BenchmarkEvalCompletion) = LlamaBenchmark.evalCompletionsJson(listOf(completion)).getJSONObject(0)

  private fun assertMatchesFixture(fixture: String, completion: BenchmarkEvalCompletion) {
    val written = Json.parseToJsonElement(encoded(completion).toString())
    val expected = ContractTest.readJson(ContractTest.fixture(fixture))
    assertTrue("$fixture: wrote $written, expected $expected", ContractTest.same(written, expected))
    assertEquals(completion, PlanJson.decodeFromString(BenchmarkEvalCompletion.serializer(), ContractTest.fixtureText(fixture)))
  }

  private companion object {
    /** The truncated fixture's `completion_tokens`: the cap the sample ran into. */
    const val TRUNCATED_TOKENS = 8192L
  }
}
