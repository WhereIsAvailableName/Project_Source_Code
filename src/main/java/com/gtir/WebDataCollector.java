package com.gtir;

import java.io.Serializable;
import java.util.*;

/**
 * Web Data Collection Layer.
 *
 * Implements Layer 2 of the system architecture — the data collection layer.
 * Orchestrates HTTP request dispatch through a modular pipeline:
 * Request Scheduler → IP Proxy Rotator → Browser Fingerprint Manager → Rate Limiter.
 *
 * Core Components:
 *   1. IPProxyRotator: dynamic proxy pool with weighted selection and cooldown
 *   2. BrowserFingerprintManager: User-Agent/fingerprint rotation
 *   3. WebDataCollector: orchestrates page collection with anti-crawling measures
 *
 * Target Platforms:
 *   - BOSS Zhipin (zhipin.com)
 *   - Liepin (liepin.com)
 *   - 51job (51job.com)
 *
 * Collection Protocol (from paper):
 *   - 20 independent tasks × 7 days = 140 task-days
 *   - 5 job categories, 4 cities, systematic rotation
 *   - Max concurrent connections: 4
 *   - Min inter-request interval: 500ms
 *   - Collection period: Dec 2025 – Feb 2026
 *
 * @author GTIR Research Team
 * @version 1.0
 */
public class WebDataCollector implements Serializable {
    private static final long serialVersionUID = 1L;

    // ==========================================================================
    // Enums
    // ==========================================================================
    public enum Platform {
        BOSS_ZHIPIN("zhipin.com"),
        LIEPIN("liepin.com"),
        JOB51("51job.com");

        public final String domain;
        Platform(String domain) { this.domain = domain; }
    }

    public enum JobCategory {
        TECHNOLOGY("技术/IT"),
        FINANCE("金融/会计"),
        HEALTHCARE("医疗/制药"),
        EDUCATION("教育/培训"),
        MANUFACTURING("制造业/工程");

        public final String name;
        JobCategory(String name) { this.name = name; }
    }

    // ==========================================================================
    // Collection configuration
    // ==========================================================================
    public static class CollectionConfig implements Serializable {
        private static final long serialVersionUID = 1L;
        public Platform platform;
        public JobCategory jobCategory;
        public String city;
        public int maxPages = 500;
        public int durationDays = 7;

        public CollectionConfig(Platform p, JobCategory j, String city) {
            this.platform = p;
            this.jobCategory = j;
            this.city = city;
        }
    }

    // ==========================================================================
    // Request metrics
    // ==========================================================================
    public static class RequestMetrics implements Serializable {
        private static final long serialVersionUID = 1L;
        public String url;
        public int statusCode;
        public long responseTimeMs;
        public boolean success;
        public boolean captcha;
        public boolean blocked;
        public int contentLength;
        public double gtirConfidence;
        public long timestamp;

        public RequestMetrics() {
            this.timestamp = System.currentTimeMillis();
        }
    }

    // ==========================================================================
    // IP Proxy Rotator
    // ==========================================================================
    public static class IPProxyRotator implements Serializable {
        private static final long serialVersionUID = 1L;

        public static class ProxyEntry implements Serializable {
            private static final long serialVersionUID = 1L;
            public String address;
            public int port;
            public double successRate = 1.0;
            public double avgResponseTime = 1000.0;
            public int consecutiveFailures = 0;
            public long cooldownUntil = 0;
            public double alpha = 0.1;  // EMA smoothing factor

            public ProxyEntry(String address, int port) {
                this.address = address;
                this.port = port;
            }

            public void recordSuccess(long responseTimeMs) {
                this.successRate = alpha * 1.0 + (1 - alpha) * this.successRate;
                this.avgResponseTime = alpha * responseTimeMs + (1 - alpha) * this.avgResponseTime;
                this.consecutiveFailures = 0;
            }

            public void recordFailure() {
                this.successRate = alpha * 0.0 + (1 - alpha) * this.successRate;
                this.consecutiveFailures++;
                if (this.consecutiveFailures >= 3) {
                    this.cooldownUntil = System.currentTimeMillis() + 300_000; // 5 min cooldown
                }
            }

            public boolean isAvailable() {
                return System.currentTimeMillis() >= cooldownUntil;
            }

            public double getWeight() {
                return successRate + 0.1; // Laplace smoothing
            }
        }

        private List<ProxyEntry> proxies = new ArrayList<>();
        private final Random rng = new Random();

        public void addProxy(String address, int port) {
            proxies.add(new ProxyEntry(address, port));
        }

        public void removeProxy(String address) {
            proxies.removeIf(p -> p.address.equals(address));
        }

        /**
         * Select a proxy using weighted random selection based on success rate.
         */
        public ProxyEntry selectProxy() {
            List<ProxyEntry> available = new ArrayList<>();
            double totalWeight = 0.0;
            for (ProxyEntry p : proxies) {
                if (p.isAvailable()) {
                    available.add(p);
                    totalWeight += p.getWeight();
                }
            }
            if (available.isEmpty()) return null;

            double r = rng.nextDouble() * totalWeight;
            double cumSum = 0.0;
            for (ProxyEntry p : available) {
                cumSum += p.getWeight();
                if (r <= cumSum) return p;
            }
            return available.get(available.size() - 1);
        }

        public int getActiveCount() {
            return (int) proxies.stream().filter(ProxyEntry::isAvailable).count();
        }
    }

    // ==========================================================================
    // Browser Fingerprint Manager
    // ==========================================================================
    public static class BrowserFingerprintManager implements Serializable {
        private static final long serialVersionUID = 1L;

        private static final String[] USER_AGENTS = {
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/119.0.0.0 Safari/537.36 Edg/119.0.0.0",
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:120.0) Gecko/20100101 Firefox/120.0",
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
            "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        };

        private static final String[] SCREEN_RESOLUTIONS = {
            "1920x1080", "2560x1440", "3840x2160",
            "1366x768", "1680x1050", "1440x900",
        };

        private static final String[] WEBGL_RENDERERS = {
            "ANGLE (NVIDIA GeForce RTX 3060)",
            "ANGLE (NVIDIA GeForce GTX 1660)",
            "ANGLE (Intel UHD Graphics 630)",
            "ANGLE (AMD Radeon RX 580)",
        };

        private final Random rng = new Random();
        private int uaIndex = 0;
        private int resolutionIndex = 0;

        public String getNextUserAgent() {
            uaIndex = (uaIndex + 1) % USER_AGENTS.length;
            return USER_AGENTS[uaIndex];
        }

        public String getNextResolution() {
            resolutionIndex = (resolutionIndex + 1) % SCREEN_RESOLUTIONS.length;
            return SCREEN_RESOLUTIONS[resolutionIndex];
        }

        public String getRandomWebGLRenderer() {
            return WEBGL_RENDERERS[rng.nextInt(WEBGL_RENDERERS.length)];
        }

        /**
         * Build complete HTTP request headers with full anti-detection measures.
         */
        public Map<String, String> buildHeaders(String referer) {
            Map<String, String> headers = new LinkedHashMap<>();
            headers.put("User-Agent", getNextUserAgent());
            headers.put("Accept", "text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8");
            headers.put("Accept-Language", "zh-CN,zh;q=0.9,en;q=0.8");
            headers.put("Accept-Encoding", "gzip, deflate, br");
            headers.put("Cache-Control", "no-cache");
            headers.put("Pragma", "no-cache");
            headers.put("Sec-Fetch-Dest", "document");
            headers.put("Sec-Fetch-Mode", "navigate");
            headers.put("Sec-Fetch-Site", "none");
            headers.put("Sec-Fetch-User", "?1");
            headers.put("Upgrade-Insecure-Requests", "1");
            if (referer != null) {
                headers.put("Referer", referer);
            }
            return headers;
        }
    }

    // ==========================================================================
    // Web Data Collector
    // ==========================================================================
    private IPProxyRotator proxyRotator;
    private BrowserFingerprintManager fingerprintManager;
    private transient QLearningAdaptiveScheduler qlearningScheduler;
    private transient QLearningAdaptiveScheduler.TokenBucketRateLimiter rateLimiter;

    private List<RequestMetrics> requestMetrics = new ArrayList<>();
    private static final int METRICS_WINDOW = 1000;

    // Collection stats
    private long totalRequests = 0;
    private long successPages = 0;
    private long blockedPages = 0;
    private long captchaPages = 0;
    private long startTime = 0;

    // ==========================================================================
    // Constructor
    // ==========================================================================
    public WebDataCollector(IPProxyRotator proxyRotator,
                             BrowserFingerprintManager fingerprintManager,
                             QLearningAdaptiveScheduler qlearningScheduler,
                             QLearningAdaptiveScheduler.TokenBucketRateLimiter rateLimiter) {
        this.proxyRotator = proxyRotator;
        this.fingerprintManager = fingerprintManager;
        this.qlearningScheduler = qlearningScheduler;
        this.rateLimiter = rateLimiter;
    }

    public WebDataCollector() {
        this(new IPProxyRotator(), new BrowserFingerprintManager(),
             new QLearningAdaptiveScheduler(),
             new QLearningAdaptiveScheduler.TokenBucketRateLimiter());
    }

    // ==========================================================================
    // Core collection methods
    // ==========================================================================

    /**
     * Collect a single page with full anti-crawling measures.
     */
    public String collectPage(String url, Map<String, String> extraHeaders) {
        // Wait for rate limiter token
        long waitTime = rateLimiter.timeUntilAvailable();
        if (waitTime > 0) {
            try { Thread.sleep(waitTime); } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
            }
        }

        if (!rateLimiter.consume()) {
            recordMetric(url, 429, 0, false, false, true, 0, 0.0);
            return null;
        }

        // Select proxy
        IPProxyRotator.ProxyEntry proxy = proxyRotator.selectProxy();
        if (proxy == null) {
            // No available proxy
            recordMetric(url, 0, 0, false, false, false, 0, 0.0);
            return null;
        }

        // Build headers
        Map<String, String> headers = fingerprintManager.buildHeaders(url);
        if (extraHeaders != null) {
            headers.putAll(extraHeaders);
        }

        // Simulate HTTP request (in production: use Apache HttpClient or OkHttp)
        long requestStart = System.currentTimeMillis();
        String response = simulateHttpRequest(url, headers, proxy);

        long responseTime = System.currentTimeMillis() - requestStart;
        totalRequests++;

        if (response == null) {
            proxy.recordFailure();
            recordMetric(url, 0, responseTime, false, false, false, 0, 0.0);
            return null;
        }

        // Check for CAPTCHA or block
        boolean isCaptcha = detectCaptcha(response);
        boolean isBlocked = detectBlock(response);

        if (isBlocked) {
            proxy.recordFailure();
            blockedPages++;
            recordMetric(url, 403, responseTime, false, false, true, response.length(), 0.0);
            return null;
        }

        proxy.recordSuccess(responseTime);

        if (isCaptcha) {
            captchaPages++;
            recordMetric(url, 200, responseTime, true, true, false, response.length(), 0.0);
        } else {
            successPages++;
        }

        // Update Q-Learning scheduler with environmental feedback
        updateEnvironmentalState();

        return response;
    }

    /**
     * Start a collection campaign across platforms, categories, and cities.
     */
    public List<Map<String, Object>> startCollectionCampaign(
            List<CollectionConfig> configs,
            java.util.function.Function<String, Object> parseCallback) {

        List<Map<String, Object>> results = new ArrayList<>();
        startTime = System.currentTimeMillis();

        for (CollectionConfig config : configs) {
            Map<String, Object> taskResult = new LinkedHashMap<>();
            taskResult.put("platform", config.platform.name());
            taskResult.put("category", config.jobCategory.name());
            taskResult.put("city", config.city);

            int pagesCollected = 0;
            for (int page = 1; page <= config.maxPages; page++) {
                String url = buildCollectionUrl(config, page);
                String html = collectPage(url, null);

                if (html == null) break; // Stop on block/captcha

                if (parseCallback != null) {
                    parseCallback.apply(html);
                }

                pagesCollected++;
            }

            taskResult.put("pages_collected", pagesCollected);
            results.add(taskResult);
        }

        return results;
    }

    private String buildCollectionUrl(CollectionConfig config, int page) {
        // Build platform-specific URL (placeholder)
        return String.format("https://www.%s/search?category=%s&city=%s&page=%d",
            config.platform.domain,
            config.jobCategory.name,
            config.city,
            page);
    }

    // ==========================================================================
    // Environmental monitoring
    // ==========================================================================
    private void updateEnvironmentalState() {
        if (requestMetrics.size() < 10) return;

        // Compute metrics from sliding window (last 50 requests, 5-min window)
        long cutoff = System.currentTimeMillis() - 300_000; // 5 min ago
        List<RequestMetrics> recent = new ArrayList<>();
        for (int i = requestMetrics.size() - 1; i >= 0; i--) {
            RequestMetrics m = requestMetrics.get(i);
            if (m.timestamp >= cutoff && recent.size() < 50) {
                recent.add(m);
            }
        }

        if (recent.isEmpty()) return;

        long successful = recent.stream().filter(m -> m.success).count();
        long captchas = recent.stream().filter(m -> m.captcha).count();
        double[] responseTimes = recent.stream()
            .mapToDouble(m -> m.responseTimeMs).sorted().toArray();

        QLearningAdaptiveScheduler.EnvironmentalState envState =
            new QLearningAdaptiveScheduler.EnvironmentalState(
                Calendar.getInstance().get(Calendar.HOUR_OF_DAY),
                recent.size(),
                (double) successful / recent.size(),
                responseTimes[responseTimes.length / 2], // median
                (double) captchas / recent.size(),
                (int) recent.stream().filter(m -> m.blocked).count(),
                recent.stream().mapToDouble(m -> m.gtirConfidence).average().orElse(0.9)
            );

        qlearningScheduler.selectAction(envState);
    }

    // ==========================================================================
    // Anti-crawling detection
    // ==========================================================================
    private boolean detectCaptcha(String html) {
        if (html == null) return false;
        String lower = html.toLowerCase();
        return lower.contains("captcha") || lower.contains("验证码")
            || lower.contains("人机验证") || lower.contains("geetest");
    }

    private boolean detectBlock(String html) {
        if (html == null) return false;
        String lower = html.toLowerCase();
        return lower.contains("ip blocked") || lower.contains("access denied")
            || lower.contains("访问被拒绝") || lower.contains("您的ip已被封禁")
            || lower.contains("too many requests");
    }

    private void recordMetric(String url, int statusCode, long responseTimeMs,
                               boolean success, boolean captcha, boolean blocked,
                               int contentLength, double gtirConfidence) {
        RequestMetrics metric = new RequestMetrics();
        metric.url = url;
        metric.statusCode = statusCode;
        metric.responseTimeMs = responseTimeMs;
        metric.success = success;
        metric.captcha = captcha;
        metric.blocked = blocked;
        metric.contentLength = contentLength;
        metric.gtirConfidence = gtirConfidence;
        requestMetrics.add(metric);

        // Trim sliding window
        while (requestMetrics.size() > METRICS_WINDOW) {
            requestMetrics.remove(0);
        }
    }

    // ==========================================================================
    // Simulated HTTP request (placeholder for HttpClient integration)
    // ==========================================================================
    private String simulateHttpRequest(String url, Map<String, String> headers,
                                        IPProxyRotator.ProxyEntry proxy) {
        // In production: use org.apache.http.client.HttpClient or OkHttp3
        // This placeholder returns simulated HTML for demonstration
        return "<html><body><div class='job-title'>Software Engineer</div></body></html>";
    }

    // ==========================================================================
    // Statistics
    // ==========================================================================
    public Map<String, Object> getCollectionStats() {
        Map<String, Object> stats = new LinkedHashMap<>();
        stats.put("total_requests", totalRequests);
        stats.put("success_pages", successPages);
        stats.put("blocked_pages", blockedPages);
        stats.put("captcha_pages", captchaPages);
        stats.put("active_proxies", proxyRotator.getActiveCount());

        // Pages per minute
        double elapsedMin = (System.currentTimeMillis() - startTime) / 60000.0;
        if (elapsedMin > 0) {
            stats.put("pages_per_minute", successPages / elapsedMin);
        } else {
            stats.put("pages_per_minute", 0.0);
        }

        stats.put("block_rate", totalRequests > 0 ? (double) blockedPages / totalRequests : 0.0);
        stats.put("captcha_rate", totalRequests > 0 ? (double) captchaPages / totalRequests : 0.0);

        return stats;
    }

    public List<RequestMetrics> getRequestMetrics() {
        return new ArrayList<>(requestMetrics);
    }
}
