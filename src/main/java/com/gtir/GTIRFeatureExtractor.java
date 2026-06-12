package com.gtir;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Random;

/**
 * GTIR (Glyph Topological Invariant Representation) Feature Extractor.
 *
 * Implements the 167-dimensional glyph feature vector as described in the paper:
 *
 *     v_g = [α·b_g ‖ β·h_g ‖ γ·p_g] ∈ R¹⁶⁷
 *
 * Components:
 *   - b_g: Bézier curve geometric features (128-d)
 *   - h_g: Hu invariant moments (7-d)
 *   - p_g: Persistent homology topological features (32-d)
 *
 * Fusion weights (determined by 5-fold cross-validation):
 *   α = 1.0, β = 2.5, γ = 1.8
 *
 * Cross-component similarity weights (grid search on validation set):
 *   w_b = 0.35, w_h = 0.35, w_p = 0.30
 *
 * Processing time: ~8.4 ± 1.2 ms/character on CPU.
 *
 * @author GTIR Research Team
 * @version 1.0
 */
public class GTIRFeatureExtractor {

    // ==========================================================================
    // Fusion weights (5-fold cross-validation)
    // ==========================================================================
    public static final double ALPHA = 1.0;   // Bézier weight
    public static final double BETA  = 2.5;   // Hu moments weight
    public static final double GAMMA = 1.8;   // Persistent homology weight

    // Component-wise similarity weights (grid search)
    public static final double W_BEZIER = 0.35;
    public static final double W_HU     = 0.35;
    public static final double W_PH     = 0.30;

    private static final Random RNG = new Random(42);

    // ==========================================================================
    // PART 1: Bézier Curve Geometric Features (128-d)
    // ==========================================================================

    /**
     * Represents a 2D point.
     */
    public static class Point2D {
        public double x, y;
        public Point2D(double x, double y) { this.x = x; this.y = y; }
        public Point2D subtract(Point2D other) { return new Point2D(x - other.x, y - other.y); }
        public double norm() { return Math.sqrt(x * x + y * y); }
        public double dot(Point2D other) { return x * other.x + y * other.y; }
    }

    /**
     * Cubic Bézier curve segment defined by 4 control points.
     */
    public static class BezierSegment {
        public Point2D P0, P1, P2, P3;
        public BezierSegment(Point2D p0, Point2D p1, Point2D p2, Point2D p3) {
            this.P0 = p0; this.P1 = p1; this.P2 = p2; this.P3 = p3;
        }
    }

    /**
     * Evaluate a cubic Bézier curve at parameter value t.
     * B(t) = (1-t)³P₀ + 3(1-t)²tP₁ + 3(1-t)t²P₂ + t³P₃
     */
    public Point2D cubicBezier(double t, Point2D P0, Point2D P1, Point2D P2, Point2D P3) {
        double mt = 1.0 - t;
        double mt2 = mt * mt;
        double mt3 = mt2 * mt;
        double t2 = t * t;
        double t3 = t2 * t;

        double x = mt3 * P0.x + 3.0 * mt2 * t * P1.x + 3.0 * mt * t2 * P2.x + t3 * P3.x;
        double y = mt3 * P0.y + 3.0 * mt2 * t * P1.y + 3.0 * mt * t2 * P2.y + t3 * P3.y;
        return new Point2D(x, y);
    }

    /**
     * First derivative of cubic Bézier curve.
     * B'(t) = 3(1-t)²(P₁-P₀) + 6(1-t)t(P₂-P₁) + 3t²(P₃-P₂)
     */
    public Point2D bezierDerivative1(double t, Point2D P0, Point2D P1, Point2D P2, Point2D P3) {
        double mt = 1.0 - t;
        double mt2 = mt * mt;
        double t2 = t * t;

        Point2D d1 = P1.subtract(P0);
        Point2D d2 = P2.subtract(P1);
        Point2D d3 = P3.subtract(P2);

        double x = 3.0 * mt2 * d1.x + 6.0 * mt * t * d2.x + 3.0 * t2 * d3.x;
        double y = 3.0 * mt2 * d1.y + 6.0 * mt * t * d2.y + 3.0 * t2 * d3.y;
        return new Point2D(x, y);
    }

    /**
     * Second derivative of cubic Bézier curve.
     * B''(t) = 6(1-t)(P₂-2P₁+P₀) + 6t(P₃-2P₂+P₁)
     */
    public Point2D bezierDerivative2(double t, Point2D P0, Point2D P1, Point2D P2, Point2D P3) {
        double mt = 1.0 - t;

        double x1 = P2.x - 2.0 * P1.x + P0.x;
        double y1 = P2.y - 2.0 * P1.y + P0.y;
        double x2 = P3.x - 2.0 * P2.x + P1.x;
        double y2 = P3.y - 2.0 * P2.y + P1.y;

        double x = 6.0 * mt * x1 + 6.0 * t * x2;
        double y = 6.0 * mt * y1 + 6.0 * t * y2;
        return new Point2D(x, y);
    }

    /**
     * Compute arc length of a cubic Bézier segment via Simpson's rule.
     * l_i = ∫₀¹ |B'(t)| dt
     */
    public double arcLength(Point2D P0, Point2D P1, Point2D P2, Point2D P3, int nSamples) {
        double h = 1.0 / nSamples;
        double sum = 0.0;
        for (int i = 1; i < nSamples; i++) {
            double t = i * h;
            Point2D deriv = bezierDerivative1(t, P0, P1, P2, P3);
            double speed = deriv.norm();
            if (i % 2 == 0) {
                sum += 2.0 * speed;
            } else {
                sum += 4.0 * speed;
            }
        }
        Point2D deriv0 = bezierDerivative1(0.0, P0, P1, P2, P3);
        Point2D deriv1 = bezierDerivative1(1.0, P0, P1, P2, P3);
        sum += deriv0.norm() + deriv1.norm();
        return (h / 3.0) * sum;
    }

    public double arcLength(Point2D P0, Point2D P1, Point2D P2, Point2D P3) {
        return arcLength(P0, P1, P2, P3, 100);
    }

    /**
     * Compute curvature energy of a cubic Bézier segment.
     * κ_i = ∫₀¹ |B''(t)| dt
     */
    public double curvatureEnergy(Point2D P0, Point2D P1, Point2D P2, Point2D P3, int nSamples) {
        double h = 1.0 / nSamples;
        double sum = 0.0;
        for (int i = 1; i < nSamples; i++) {
            double t = i * h;
            Point2D deriv2 = bezierDerivative2(t, P0, P1, P2, P3);
            double curvature = deriv2.norm();
            if (i % 2 == 0) {
                sum += 2.0 * curvature;
            } else {
                sum += 4.0 * curvature;
            }
        }
        Point2D d20 = bezierDerivative2(0.0, P0, P1, P2, P3);
        Point2D d21 = bezierDerivative2(1.0, P0, P1, P2, P3);
        sum += d20.norm() + d21.norm();
        return (h / 3.0) * sum;
    }

    public double curvatureEnergy(Point2D P0, Point2D P1, Point2D P2, Point2D P3) {
        return curvatureEnergy(P0, P1, P2, P3, 100);
    }

    /**
     * Compute area of control polygon using the shoelace formula.
     */
    public double polygonArea(Point2D P0, Point2D P1, Point2D P2, Point2D P3) {
        double[] xs = {P0.x, P1.x, P2.x, P3.x};
        double[] ys = {P0.y, P1.y, P2.y, P3.y};
        double sum1 = 0.0, sum2 = 0.0;
        int n = 4;
        for (int i = 0; i < n; i++) {
            sum1 += xs[i] * ys[(i + 1) % n];
            sum2 += ys[i] * xs[(i + 1) % n];
        }
        return 0.5 * Math.abs(sum1 - sum2);
    }

    /**
     * Scale-invariant shape descriptor: control polygon area ratio.
     * r_i = Area(P₀P₁P₂P₃) / l_i²
     */
    public double controlPolygonAreaRatio(Point2D P0, Point2D P1, Point2D P2, Point2D P3) {
        double area = polygonArea(P0, P1, P2, P3);
        double length = arcLength(P0, P1, P2, P3);
        if (length < 1e-10) return 0.0;
        return area / (length * length);
    }

    /**
     * Extract 128-dimensional Bézier curve geometric features.
     *
     * For each cubic Bézier segment: arc length l_i, curvature energy κ_i,
     * control polygon area ratio r_i → aggregated into 128-d histogram
     * via soft assignment to cluster centers.
     */
    public double[] bezierGeometricFeatures(List<BezierSegment> segments,
                                            int nClusters,
                                            double[][] clusterCenters) {
        if (segments.isEmpty()) {
            return new double[nClusters];
        }

        int n = segments.size();
        double[][] segmentFeatures = new double[n][3];

        for (int i = 0; i < n; i++) {
            BezierSegment seg = segments.get(i);
            segmentFeatures[i][0] = arcLength(seg.P0, seg.P1, seg.P2, seg.P3);
            segmentFeatures[i][1] = curvatureEnergy(seg.P0, seg.P1, seg.P2, seg.P3);
            segmentFeatures[i][2] = controlPolygonAreaRatio(seg.P0, seg.P1, seg.P2, seg.P3);
        }

        // Normalize features to [0, 1]
        double[] minVals = {Double.MAX_VALUE, Double.MAX_VALUE, Double.MAX_VALUE};
        double[] maxVals = {Double.MIN_VALUE, Double.MIN_VALUE, Double.MIN_VALUE};
        for (int i = 0; i < n; i++) {
            for (int d = 0; d < 3; d++) {
                if (segmentFeatures[i][d] < minVals[d]) minVals[d] = segmentFeatures[i][d];
                if (segmentFeatures[i][d] > maxVals[d]) maxVals[d] = segmentFeatures[i][d];
            }
        }

        double[][] normalized = new double[n][3];
        for (int i = 0; i < n; i++) {
            for (int d = 0; d < 3; d++) {
                double range = maxVals[d] - minVals[d];
                if (range < 1e-10) range = 1.0;
                normalized[i][d] = (segmentFeatures[i][d] - minVals[d]) / range;
            }
        }

        // Generate or use provided cluster centers
        if (clusterCenters == null) {
            clusterCenters = new double[nClusters][3];
            for (int c = 0; c < nClusters; c++) {
                int idx = c % n;
                System.arraycopy(normalized[idx], 0, clusterCenters[c], 0, 3);
            }
            // Pad remaining clusters with random centers if needed
            if (n < nClusters) {
                for (int c = n; c < nClusters; c++) {
                    for (int d = 0; d < 3; d++) {
                        clusterCenters[c][d] = RNG.nextDouble();
                    }
                }
            }
        }

        // Soft assignment to clusters using Gaussian kernel
        double sigma = 0.1;
        double[] histogram = new double[nClusters];

        for (int i = 0; i < n; i++) {
            double[] weights = new double[nClusters];
            double weightSum = 0.0;
            for (int c = 0; c < nClusters; c++) {
                double distSq = 0.0;
                for (int d = 0; d < 3; d++) {
                    double diff = clusterCenters[c][d] - normalized[i][d];
                    distSq += diff * diff;
                }
                weights[c] = Math.exp(-distSq / (2.0 * sigma * sigma));
                weightSum += weights[c];
            }
            for (int c = 0; c < nClusters; c++) {
                histogram[c] += weights[c] / weightSum;
            }
        }

        // L1-normalize histogram
        double histSum = 0.0;
        for (int c = 0; c < nClusters; c++) histSum += histogram[c];
        if (histSum > 0) {
            for (int c = 0; c < nClusters; c++) histogram[c] /= histSum;
        }

        return histogram;
    }

    // ==========================================================================
    // PART 2: Hu Invariant Moments (7-d)
    // ==========================================================================

    /**
     * Compute the 7 Hu invariant moments from a normalized 64×64 binary glyph image.
     * h_i = sign(φ_i) · log(1 + |φ_i|)
     */
    public double[] computeHuMoments(double[][] glyphImage) {
        int h = glyphImage.length;
        int w = glyphImage[0].length;
        double[] moments = new double[7];

        // Compute m00 (total mass)
        double m00 = 0.0;
        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {
                m00 += glyphImage[y][x];
            }
        }
        if (m00 < 1e-10) return moments;

        // Centroid
        double xBar = 0.0, yBar = 0.0;
        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {
                xBar += x * glyphImage[y][x];
                yBar += y * glyphImage[y][x];
            }
        }
        xBar /= m00;
        yBar /= m00;

        // Central moments μ_pq
        double mu11 = 0.0, mu20 = 0.0, mu02 = 0.0;
        double mu21 = 0.0, mu12 = 0.0, mu30 = 0.0, mu03 = 0.0;

        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {
                double dx = x - xBar;
                double dy = y - yBar;
                double val = glyphImage[y][x];
                mu11 += dx * dy * val;
                mu20 += dx * dx * val;
                mu02 += dy * dy * val;
                mu21 += dx * dx * dy * val;
                mu12 += dx * dy * dy * val;
                mu30 += dx * dx * dx * val;
                mu03 += dy * dy * dy * val;
            }
        }

        // Scale-invariant normalized moments
        double scale = 1.0 + (mu20 + mu02) / 2.0;
        double m00Scale = Math.pow(m00, scale);

        double eta11 = mu11 / m00Scale;
        double eta20 = mu20 / m00Scale;
        double eta02 = mu02 / m00Scale;
        double eta21 = mu21 / m00Scale;
        double eta12 = mu12 / m00Scale;
        double eta30 = mu30 / m00Scale;
        double eta03 = mu03 / m00Scale;

        // Seven Hu moments (canonical formulas)
        double phi1 = eta20 + eta02;
        double phi2 = (eta20 - eta02) * (eta20 - eta02) + 4.0 * eta11 * eta11;
        double phi3 = (eta30 - 3.0 * eta12) * (eta30 - 3.0 * eta12)
                    + (3.0 * eta21 - eta03) * (3.0 * eta21 - eta03);
        double phi4 = (eta30 + eta12) * (eta30 + eta12)
                    + (eta21 + eta03) * (eta21 + eta03);

        double phi5 = (eta30 - 3.0 * eta12) * (eta30 + eta12)
                    * ((eta30 + eta12) * (eta30 + eta12) - 3.0 * (eta21 + eta03) * (eta21 + eta03))
                    + (3.0 * eta21 - eta03) * (eta21 + eta03)
                    * (3.0 * (eta30 + eta12) * (eta30 + eta12) - (eta21 + eta03) * (eta21 + eta03));

        double phi6 = (eta20 - eta02)
                    * ((eta30 + eta12) * (eta30 + eta12) - (eta21 + eta03) * (eta21 + eta03))
                    + 4.0 * eta11 * (eta30 + eta12) * (eta21 + eta03);

        double phi7 = (3.0 * eta21 - eta03) * (eta30 + eta12)
                    * ((eta30 + eta12) * (eta30 + eta12) - 3.0 * (eta21 + eta03) * (eta21 + eta03))
                    - (eta30 - 3.0 * eta12) * (eta21 + eta03)
                    * (3.0 * (eta30 + eta12) * (eta30 + eta12) - (eta21 + eta03) * (eta21 + eta03));

        double[] phis = {phi1, phi2, phi3, phi4, phi5, phi6, phi7};

        // Signed logarithm for numerical stability
        for (int i = 0; i < 7; i++) {
            moments[i] = Math.signum(phis[i]) * Math.log1p(Math.abs(phis[i]));
        }

        return moments;
    }

    // ==========================================================================
    // PART 3: Persistent Homology Topological Features (32-d)
    // ==========================================================================

    /**
     * Farthest-point sampling: reduce point set to nSamples representative points.
     * Reduces from ~4096 foreground pixels to 200 points.
     */
    public double[][] farthestPointSampling(double[][] points, int nSamples) {
        int n = points.length;
        if (n <= nSamples) return deepCopy(points);

        double[][] sampled = new double[nSamples][2];
        int startIdx = RNG.nextInt(n);
        sampled[0] = new double[]{points[startIdx][0], points[startIdx][1]};

        double[] minDists = new double[n];
        Arrays.fill(minDists, Double.MAX_VALUE);
        boolean[] selected = new boolean[n];
        selected[startIdx] = true;

        for (int s = 1; s < nSamples; s++) {
            double[] lastPt = sampled[s - 1];
            double maxDist = -1.0;
            int nextIdx = -1;

            for (int i = 0; i < n; i++) {
                if (selected[i]) continue;
                double dx = points[i][0] - lastPt[0];
                double dy = points[i][1] - lastPt[1];
                double dist = dx * dx + dy * dy;
                if (dist < minDists[i]) minDists[i] = dist;
                if (minDists[i] > maxDist) {
                    maxDist = minDists[i];
                    nextIdx = i;
                }
            }

            if (nextIdx < 0) break;
            sampled[s] = new double[]{points[nextIdx][0], points[nextIdx][1]};
            selected[nextIdx] = true;
        }

        return sampled;
    }

    private double[][] deepCopy(double[][] src) {
        double[][] dst = new double[src.length][];
        for (int i = 0; i < src.length; i++) {
            dst[i] = src[i].clone();
        }
        return dst;
    }

    /**
     * Compute Euclidean distance matrix for a point cloud.
     */
    public double[][] computeDistanceMatrix(double[][] points) {
        int n = points.length;
        double[][] D = new double[n][n];
        for (int i = 0; i < n; i++) {
            for (int j = i + 1; j < n; j++) {
                double dx = points[i][0] - points[j][0];
                double dy = points[i][1] - points[j][1];
                D[i][j] = D[j][i] = Math.sqrt(dx * dx + dy * dy);
            }
        }
        return D;
    }

    /**
     * Union-Find data structure for persistence computation.
     */
    private static class UnionFind {
        int[] parent, rank;
        double[] birth;

        UnionFind(int n) {
            parent = new int[n];
            rank = new int[n];
            birth = new double[n];
            for (int i = 0; i < n; i++) parent[i] = i;
        }

        int find(int x) {
            while (parent[x] != x) {
                parent[x] = parent[parent[x]];
                x = parent[x];
            }
            return x;
        }

        void union(int x, int y) {
            int rx = find(x), ry = find(y);
            if (rx == ry) return;
            if (rank[rx] < rank[ry]) {
                parent[rx] = ry;
            } else if (rank[rx] > rank[ry]) {
                parent[ry] = rx;
            } else {
                parent[ry] = rx;
                rank[rx]++;
            }
        }
    }

    /**
     * Persistence pair: (birth, death) epsilon values.
     */
    public static class PersistencePair {
        public double birth, death;
        public PersistencePair(double birth, double death) {
            this.birth = birth; this.death = death;
        }
        public double lifetime() { return death - birth; }
    }

    /**
     * Vietoris-Rips filtration result.
     */
    public static class FiltrationResult {
        public List<PersistencePair> pairsH0;
        public List<PersistencePair> pairsH1;
        public FiltrationResult() {
            pairsH0 = new ArrayList<>();
            pairsH1 = new ArrayList<>();
        }
    }

    /**
     * Simulate Vietoris-Rips filtration for persistent homology computation.
     * Tracks H₀ (connected components) and H₁ (holes/loops) across
     * filtration parameter ε ∈ [0, epsilonMax].
     */
    public FiltrationResult vietorisRipsFiltration(double[][] points,
                                                    double epsilonMax,
                                                    int nSteps) {
        int n = points.length;
        FiltrationResult result = new FiltrationResult();

        if (n < 3) {
            result.pairsH0.add(new PersistencePair(0.0, epsilonMax));
            return result;
        }

        double[][] D = computeDistanceMatrix(points);
        double[] epsilons = new double[nSteps];
        for (int i = 0; i < nSteps; i++) {
            epsilons[i] = epsilonMax * i / (nSteps - 1);
        }

        // H₀: Track connected components through Union-Find
        UnionFind uf = new UnionFind(n);
        double[] componentBirth = new double[n];
        double[] componentDeath = new double[n];
        Arrays.fill(componentDeath, Double.POSITIVE_INFINITY);

        for (int epsIdx = 0; epsIdx < nSteps; epsIdx++) {
            double eps = epsilons[epsIdx];
            for (int i = 0; i < n; i++) {
                for (int j = i + 1; j < n; j++) {
                    if (D[i][j] <= eps) {
                        int ri = uf.find(i);
                        int rj = uf.find(j);
                        if (ri != rj) {
                            // Merge: younger component dies
                            if (componentBirth[ri] < componentBirth[rj]) {
                                componentDeath[rj] = eps;
                                result.pairsH0.add(new PersistencePair(componentBirth[rj], eps));
                            } else {
                                componentDeath[ri] = eps;
                                result.pairsH0.add(new PersistencePair(componentBirth[ri], eps));
                            }
                            uf.union(i, j);
                        }
                    }
                }
            }
        }

        // Remaining components live until epsilonMax
        boolean[] counted = new boolean[n];
        for (int i = 0; i < n; i++) {
            int ri = uf.find(i);
            if (!counted[ri] && componentDeath[ri] == Double.POSITIVE_INFINITY) {
                counted[ri] = true;
                result.pairsH0.add(new PersistencePair(componentBirth[ri], epsilonMax));
            }
        }

        // H₁: Approximate via triangle filling (simplified)
        if (n >= 3) {
            for (int i = 0; i < n; i++) {
                for (int j = i + 1; j < n; j++) {
                    for (int k = j + 1; k < n; k++) {
                        double[] edges = {D[i][j], D[j][k], D[k][i]};
                        Arrays.sort(edges);
                        double birth = edges[1];  // cycle forms with 2 edges
                        double death = edges[2];  // hole fills with 3rd edge
                        if (birth < death && birth <= epsilonMax) {
                            result.pairsH1.add(
                                new PersistencePair(birth, Math.min(death, epsilonMax)));
                        }
                    }
                }
            }
        }

        return result;
    }

    /**
     * Compute persistence statistics: mean, max, sum, variance of lifetimes
     * for H₀ and H₁ → 8-dimensional feature vector.
     */
    public double[] computePersistenceStatistics(FiltrationResult result) {
        double[] h0Lifetimes = result.pairsH0.stream()
            .mapToDouble(PersistencePair::lifetime).toArray();
        double[] h1Lifetimes = result.pairsH1.stream()
            .mapToDouble(PersistencePair::lifetime).toArray();

        if (h0Lifetimes.length == 0) h0Lifetimes = new double[]{0.0};
        if (h1Lifetimes.length == 0) h1Lifetimes = new double[]{0.0};

        return new double[] {
            mean(h0Lifetimes), max(h0Lifetimes), sum(h0Lifetimes), variance(h0Lifetimes),
            mean(h1Lifetimes), max(h1Lifetimes), sum(h1Lifetimes), variance(h1Lifetimes)
        };
    }

    /**
     * Compute bottleneck distance features to 8 reference diagrams.
     */
    public double[] computeBottleneckFeatures(List<PersistencePair> pairs,
                                               List<List<PersistencePair>> referenceDiagrams) {
        double[] features = new double[8];

        double[] qLifetimes = pairs.stream()
            .mapToDouble(PersistencePair::lifetime).sorted().toArray();

        for (int i = 0; i < 8 && i < referenceDiagrams.size(); i++) {
            double[] rLifetimes = referenceDiagrams.get(i).stream()
                .mapToDouble(PersistencePair::lifetime).sorted().toArray();

            int nMax = Math.max(qLifetimes.length, rLifetimes.length);
            double[] qPadded = pad(qLifetimes, nMax);
            double[] rPadded = pad(rLifetimes, nMax);

            double maxDiff = 0.0;
            for (int j = 0; j < nMax; j++) {
                maxDiff = Math.max(maxDiff, Math.abs(qPadded[j] - rPadded[j]));
            }
            features[i] = maxDiff;
        }

        return features;
    }

    /**
     * Compute persistence landscape values.
     * 4 landscape functions × 2 resolution levels for H₀ and H₁ → 16-d.
     */
    public double[] computePersistenceLandscapes(List<PersistencePair> pairsH0,
                                                  List<PersistencePair> pairsH1,
                                                  int nLandscapes, int nLevels) {
        double[] landscapes = new double[16];

        double[] h0Vals = computeLandscapeValues(pairsH0, nLandscapes, nLevels);
        double[] h1Vals = computeLandscapeValues(pairsH1, nLandscapes, nLevels);

        System.arraycopy(h0Vals, 0, landscapes, 0, Math.min(h0Vals.length, 8));
        System.arraycopy(h1Vals, 0, landscapes, 8, Math.min(h1Vals.length, 8));

        return landscapes;
    }

    private double[] computeLandscapeValues(List<PersistencePair> pairs,
                                             int nLandscapes, int nLevels) {
        double[] vals = new double[nLandscapes * nLevels];
        if (pairs.isEmpty()) return vals;

        // Sort by lifetime descending
        pairs.sort((a, b) -> Double.compare(b.lifetime(), a.lifetime()));

        for (int level = 0; level < nLevels; level++) {
            double scale = Math.pow(0.5, level);
            for (int land = 0; land < Math.min(nLandscapes, pairs.size()); land++) {
                int idx = land + level * nLandscapes;
                if (idx < vals.length) {
                    PersistencePair p = pairs.get(land);
                    double midpoint = (p.birth + p.death) / 2.0;
                    vals[idx] = midpoint * p.lifetime() * scale;
                }
            }
        }
        return vals;
    }

    /**
     * Compute 32-dimensional persistent homology topological features.
     *
     * Assembly: 8 stats + 8 bottleneck + 16 landscape = 32-d
     */
    public double[] persistentHomologyFeatures(double[][] glyphImage,
                                                List<List<PersistencePair>> refH0Diagrams,
                                                List<List<PersistencePair>> refH1Diagrams,
                                                int nSamples, double epsilonMax, int nSteps) {
        int h = glyphImage.length;
        int w = glyphImage[0].length;

        // Extract foreground pixel coordinates
        List<double[]> fgList = new ArrayList<>();
        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {
                if (glyphImage[y][x] > 0.5) {
                    fgList.add(new double[]{
                        (double) x / w * epsilonMax,
                        (double) y / h * epsilonMax
                    });
                }
            }
        }

        if (fgList.isEmpty()) return new double[32];

        double[][] fgCoords = fgList.toArray(new double[0][]);
        double[][] sampled = farthestPointSampling(fgCoords, nSamples);

        FiltrationResult filtration = vietorisRipsFiltration(sampled, epsilonMax, nSteps);

        // (1) Persistence statistics: 8-d
        double[] stats = computePersistenceStatistics(filtration);

        // (2) Bottleneck distances: 8-d
        List<List<PersistencePair>> rH0 = refH0Diagrams != null ? refH0Diagrams
            : createEmptyRefDiagrams(8);
        List<List<PersistencePair>> rH1 = refH1Diagrams != null ? refH1Diagrams
            : createEmptyRefDiagrams(8);
        double[] bottleH0 = computeBottleneckFeatures(filtration.pairsH0, rH0);
        double[] bottleH1 = computeBottleneckFeatures(filtration.pairsH1, rH1);
        double[] bottleFeatures = new double[8];
        for (int i = 0; i < 8; i++) bottleFeatures[i] = (bottleH0[i] + bottleH1[i]) / 2.0;

        // (3) Persistence landscapes: 16-d
        double[] landscapeFeatures = computePersistenceLandscapes(
            filtration.pairsH0, filtration.pairsH1, 4, 2);

        // Concatenate: 8 + 8 + 16 = 32
        double[] pG = new double[32];
        System.arraycopy(stats, 0, pG, 0, 8);
        System.arraycopy(bottleFeatures, 0, pG, 8, 8);
        System.arraycopy(landscapeFeatures, 0, pG, 16, 16);

        return pG;
    }

    private List<List<PersistencePair>> createEmptyRefDiagrams(int n) {
        List<List<PersistencePair>> refs = new ArrayList<>();
        for (int i = 0; i < n; i++) refs.add(new ArrayList<>());
        return refs;
    }

    // ==========================================================================
    // PART 4: GTIR Feature Fusion & Similarity
    // ==========================================================================

    /**
     * Extract the complete 167-dimensional GTIR feature vector.
     * v_g = [α·b_g ‖ β·h_g ‖ γ·p_g] ∈ R¹⁶⁷
     */
    public double[] extractGTIR(double[][] glyphImage,
                                 List<BezierSegment> controlPoints,
                                 double[][] clusterCenters,
                                 List<List<PersistencePair>> refH0Diagrams,
                                 List<List<PersistencePair>> refH1Diagrams) {
        // (1) Bézier geometric features: 128-d
        double[] bG = bezierGeometricFeatures(controlPoints, 128, clusterCenters);

        // (2) Hu invariant moments: 7-d
        double[] hG = computeHuMoments(glyphImage);

        // (3) Persistent homology features: 32-d
        double[] pG = persistentHomologyFeatures(glyphImage, refH0Diagrams, refH1Diagrams,
            200, 2.0, 50);

        // Weighted concatenation
        double[] vG = new double[167];
        for (int i = 0; i < 128; i++) vG[i] = ALPHA * bG[i];
        for (int i = 0; i < 7; i++) vG[128 + i] = BETA * hG[i];
        for (int i = 0; i < 32; i++) vG[135 + i] = GAMMA * pG[i];

        return vG;
    }

    /**
     * Extract GTIR from a glyph image with automatic Bézier segment approximation.
     */
    public double[] extractGTIRFromGlyph(double[][] glyphImage,
                                          List<BezierSegment> controlPoints) {
        return extractGTIR(glyphImage,
            controlPoints != null ? controlPoints : approximateBezierSegments(glyphImage),
            null, null, null);
    }

    /**
     * Approximate Bézier segments from a binary glyph image contour.
     */
    private List<BezierSegment> approximateBezierSegments(double[][] glyphImage) {
        List<BezierSegment> segments = new ArrayList<>();
        int h = glyphImage.length, w = glyphImage[0].length;

        // Simple contour extraction via edge detection
        List<Point2D> contourPts = new ArrayList<>();
        for (int y = 1; y < h - 1; y++) {
            for (int x = 1; x < w - 1; x++) {
                if (glyphImage[y][x] > 0.5) {
                    // Check if this is an edge pixel
                    int neighbors = 0;
                    if (glyphImage[y-1][x] < 0.5) neighbors++;
                    if (glyphImage[y+1][x] < 0.5) neighbors++;
                    if (glyphImage[y][x-1] < 0.5) neighbors++;
                    if (glyphImage[y][x+1] < 0.5) neighbors++;
                    if (neighbors >= 1) {
                        contourPts.add(new Point2D(x, y));
                    }
                }
            }
        }

        if (contourPts.size() < 4) return segments;

        // Group into approximate Bézier segments (every 4 points)
        for (int i = 0; i < contourPts.size() - 3; i += 4) {
            segments.add(new BezierSegment(
                contourPts.get(i),
                contourPts.get(Math.min(i + 1, contourPts.size() - 1)),
                contourPts.get(Math.min(i + 2, contourPts.size() - 1)),
                contourPts.get(Math.min(i + 3, contourPts.size() - 1))
            ));
        }

        return segments;
    }

    /**
     * Compute cosine similarity between two vectors.
     */
    public double cosineSimilarity(double[] v1, double[] v2) {
        double dot = 0.0, norm1 = 0.0, norm2 = 0.0;
        for (int i = 0; i < v1.length; i++) {
            dot += v1[i] * v2[i];
            norm1 += v1[i] * v1[i];
            norm2 += v2[i] * v2[i];
        }
        norm1 = Math.sqrt(norm1);
        norm2 = Math.sqrt(norm2);
        if (norm1 < 1e-10 || norm2 < 1e-10) return 0.0;
        return dot / (norm1 * norm2);
    }

    /**
     * Component-weighted cosine similarity between two GTIR vectors.
     * sim(g₁, g₂) = w_b·cos(b₁, b₂) + w_h·cos(h₁, h₂) + w_p·cos(p₁, p₂)
     */
    public double gtirWeightedCosineSimilarity(double[] v1, double[] v2) {
        double[] b1 = Arrays.copyOfRange(v1, 0, 128);
        double[] h1 = Arrays.copyOfRange(v1, 128, 135);
        double[] p1 = Arrays.copyOfRange(v1, 135, 167);

        double[] b2 = Arrays.copyOfRange(v2, 0, 128);
        double[] h2 = Arrays.copyOfRange(v2, 128, 135);
        double[] p2 = Arrays.copyOfRange(v2, 135, 167);

        return W_BEZIER * cosineSimilarity(b1, b2)
             + W_HU * cosineSimilarity(h1, h2)
             + W_PH * cosineSimilarity(p1, p2);
    }

    // ==========================================================================
    // Statistical Utilities
    // ==========================================================================

    private double mean(double[] arr) {
        double s = 0.0;
        for (double v : arr) s += v;
        return s / arr.length;
    }

    private double max(double[] arr) {
        double m = Double.NEGATIVE_INFINITY;
        for (double v : arr) if (v > m) m = v;
        return m;
    }

    private double sum(double[] arr) {
        double s = 0.0;
        for (double v : arr) s += v;
        return s;
    }

    private double variance(double[] arr) {
        double m = mean(arr);
        double s = 0.0;
        for (double v : arr) s += (v - m) * (v - m);
        return s / arr.length;
    }

    private double[] pad(double[] arr, int targetLen) {
        double[] padded = new double[targetLen];
        System.arraycopy(arr, 0, padded, 0, Math.min(arr.length, targetLen));
        return padded;
    }
}
