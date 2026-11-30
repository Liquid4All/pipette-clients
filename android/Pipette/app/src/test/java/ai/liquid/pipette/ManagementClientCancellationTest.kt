package ai.liquid.pipette

import androidx.test.core.app.ApplicationProvider
import java.net.ServerSocket
import java.net.Socket
import java.util.Collections
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import kotlin.concurrent.thread
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.TimeoutCancellationException
import kotlinx.coroutines.async
import kotlinx.coroutines.cancel
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeoutOrNull
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config

/**
 * Cancelling a conditional GET abandons the read: once the connection is torn down, the await reports the cancellation, never the socket error the
 * teardown caused. Driven against a local server that accepts and says nothing. Every accepted socket is closed on cue, retries included: the JDK
 * retries an idempotent GET on a fresh connection when the first closes unanswered, so one accepted socket is not the whole conversation. The closes
 * stand in for what `disconnect()` does to the socket on Android; a host JVM does not wake a blocked reader when another thread closes its socket, so
 * the test cannot rely on that here.
 */
@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34], application = android.app.Application::class)
class ManagementClientCancellationTest {
  @Test
  fun aCancelledFetchReportsCancellationOnceTheConnectionIsTornDown() {
    val accepted = CountDownLatch(1)
    val sockets = Collections.synchronizedList(mutableListOf<Socket>())
    val server = ServerSocket(0)
    val serverThread =
      thread(isDaemon = true) {
        runCatching {
          while (true) {
            sockets += server.accept()
            accepted.countDown()
          }
        }
      }
    val scope = CoroutineScope(Dispatchers.IO + Job())
    try {
      val client = ManagementClient(Secrets(ApplicationProvider.getApplicationContext()))
      val outcome = runBlocking {
        val fetch = scope.async { client.fetchBenchmarks("http://127.0.0.1:${server.localPort}", null) }
        assertTrue("server never accepted", accepted.await(10, TimeUnit.SECONDS))
        fetch.cancel()
        // Tear down every attempt, including retries the close itself provokes.
        val teardownDeadline = System.currentTimeMillis() + 5_000
        while (!fetch.isCompleted && System.currentTimeMillis() < teardownDeadline) {
          synchronized(sockets) { sockets.forEach { runCatching { it.close() } } }
          Thread.sleep(50)
        }
        runCatching { withTimeoutOrNull(15_000) { fetch.await() } }
      }

      val error = outcome.exceptionOrNull()
      assertTrue("expected a cancellation, got $outcome", error is CancellationException && error !is TimeoutCancellationException)
    } finally {
      scope.cancel()
      synchronized(sockets) { sockets.forEach { runCatching { it.close() } } }
      server.close()
      serverThread.interrupt()
    }
  }
}
