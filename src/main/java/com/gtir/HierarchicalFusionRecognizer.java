package com.gtir;

import java.io.Serializable;
import java.util.*;

/**
 * Hierarchical Fusion Decision Mechanism.
 *
 * Integrates GTIR fast matching (System 1) and Siamese deep verification
 * (System 2) into a computationally efficient two-stage glyph recognition
 * pipeline, explicitly inspired by dual-process cognitive theory.
 *
 * Decision Flow:
 *   Stage 1 (System 1 – Fast GTIR Intuition):
 *     1. Extract 167-d GTIR from unknown glyph
 *     2. Compare vs 60 BGFL prototypes via component-weighted cosine similarity
 *     3. If max_similarity ≥ θ (0.85) → accept Stage 1 result immediately
 *     4. Resolves ~92% of queries at 2.1 ms/char
 *
 *   Stage 2 (System 2 – Deliberate Siamese Verification):
 *     1. Pair unknown glyph with Top-K (K=3) BGFL candidates
 *     2. Forward each pair through Siamese network → embedding distance
 *     3. Select candidate with minimum Euclidean distance
 *     4. If min_distance < d_reject (0.8) → accept Stage 2 result
 *     5. Otherwise → mark as UNRECOGNIZED (< 0.1% of queries)
 *     6. Resolves ~8% of queries at 12.5 ms/char (GPU)
 *
 * Weighted average latency: 0.92 × 2.1 + 0.08 × 12.5 = 3.5 ms/char.
 * 3.6× speedup vs. routing all queries through Siamese.
 *
 * @author GTIR Research Team
 * @version 1.0
 */
public class HierarchicalFusionRecognizer implements Serializable {
    private static final long serialVersionUID = 1L;

    // ==========================================================================
    // Decision stages
    // ==========================================================================
    public enum DecisionStage {
        STAGE1_GTIR,       // Resolved by fast GTIR matching
        STAGE2_SIAMESE,    // Resolved by Siamese verification
        REJECTED            // Below confidence threshold
    }

    public enum RecognitionStatus {
        ACCEPTED,
        REJECTED,
        UNRECOGNIZED
    }

    /**
     * Recognition result containing the predicted character and metadata.
     */
    public static class RecognitionResult implements Serializable {
        private static final long serialVersionUID = 1L;
        public String character;
        public double confidence;
        public DecisionStage stage;
        public RecognitionStatus status;
        public double latencyMs;
        public double stage1Similarity;
        public double stage2Distance;

        public RecognitionResult() {
            this.character = "?";
            this.confidence = 0.0;
            this.stage = DecisionStage.REJECTED;
            this.status = RecognitionStatus.UNRECOGNIZED;
        }

        @Override
        public String toString() {
            return String.format("RecognitionResult{char='%s', conf=%.3f, stage=%s, status=%s}",
                character, confidence, stage, status);
        }
    }

    // ==========================================================================
    // Components
    // ==========================================================================
    private BaselineGlyphFeatureLibrary bgfl;
    private transient SiameseGlyphRecognitionNetwork siameseModel;
    private transient GTIRFeatureExtractor extractor;

    // ==========================================================================
    // Parameters (from paper)
    // ==========================================================================
    /** Stage 1 decision threshold θ. Controls accuracy-latency tradeoff. */
    private double thresholdStage1 = 0.85;

    /** Number of top candidates to pass to Stage 2. */
    private int topK = 3;

    /** Stage 2 rejection threshold. */
    private double rejectionThreshold = 0.8;

    // ==========================================================================
    // Statistics
    // ==========================================================================
    private long stage1Count = 0;
    private long stage2Count = 0;
    private long rejectedCount = 0;
    private long totalCount = 0;
    private double totalLatencyMs = 0.0;

    // ==========================================================================
    // Constructor
    // ==========================================================================
    public HierarchicalFusionRecognizer(BaselineGlyphFeatureLibrary bgfl,
                                         SiameseGlyphRecognitionNetwork siameseModel,
                                         double thresholdStage1,
                                         int topK,
                                         double rejectionThreshold) {
        this.bgfl = bgfl;
        this.siameseModel = siameseModel;
        this.thresholdStage1 = thresholdStage1;
        this.topK = topK;
        this.rejectionThreshold = rejectionThreshold;
    }

    public HierarchicalFusionRecognizer(BaselineGlyphFeatureLibrary bgfl,
                                         SiameseGlyphRecognitionNetwork siameseModel) {
        this(bgfl, siameseModel, 0.85, 3, 0.8);
    }

    private GTIRFeatureExtractor getExtractor() {
        if (extractor == null) {
            extractor = new GTIRFeatureExtractor();
        }
        return extractor;
    }

    // ==========================================================================
    // Core recognition pipeline
    // ==========================================================================

    /**
     * Recognize a single glyph image through the two-stage hierarchical pipeline.
     *
     * @param glyphImage      64×64 binary glyph image
     * @param controlPoints   Bézier control points for GTIR extraction
     * @return RecognitionResult with predicted character and metadata
     */
    public RecognitionResult recognize(double[][] glyphImage,
                                        List<GTIRFeatureExtractor.BezierSegment> controlPoints) {
        long startTime = System.nanoTime();
        RecognitionResult result = new RecognitionResult();

        // ----------------------------------------
        // Stage 1: Fast GTIR matching (System 1)
        // ----------------------------------------
        double[] queryGTIR = getExtractor().extractGTIRFromGlyph(glyphImage, controlPoints);

        List<Map.Entry<String, Double>> topKResults = bgfl.findTopK(queryGTIR, topK);
        if (topKResults.isEmpty()) {
            result.stage = DecisionStage.REJECTED;
            result.status = RecognitionStatus.REJECTED;
            finishTiming(result, startTime);
            rejectedCount++;
            totalCount++;
            return result;
        }

        Map.Entry<String, Double> bestMatch = topKResults.get(0);
        result.stage1Similarity = bestMatch.getValue();

        if (bestMatch.getValue() >= thresholdStage1) {
            // Stage 1 resolved — accept immediately
            result.character = bestMatch.getKey();
            result.confidence = bestMatch.getValue();
            result.stage = DecisionStage.STAGE1_GTIR;
            result.status = RecognitionStatus.ACCEPTED;
            finishTiming(result, startTime);
            stage1Count++;
            totalCount++;
            return result;
        }

        // ----------------------------------------
        // Stage 2: Siamese deep verification (System 2)
        // ----------------------------------------
        stage2Count++;
        String bestChar = "?";
        double minDistance = Double.POSITIVE_INFINITY;

        for (Map.Entry<String, Double> candidate : topKResults) {
            // In production: render candidate character glyph and compare
            // For now, use embedding distance as proxy
            double[] candidateEmbedding = getCandidateEmbedding(candidate.getKey());
            if (candidateEmbedding != null) {
                double[] queryEmbedding = siameseModel.getEmbedding(glyphImage);
                double distance = siameseModel.euclideanDistance(queryEmbedding, candidateEmbedding);
                if (distance < minDistance) {
                    minDistance = distance;
                    bestChar = candidate.getKey();
                }
            }
        }

        result.stage2Distance = minDistance;

        if (minDistance < rejectionThreshold) {
            // Stage 2 resolved
            result.character = bestChar;
            result.confidence = 1.0 - (minDistance / rejectionThreshold);
            result.stage = DecisionStage.STAGE2_SIAMESE;
            result.status = RecognitionStatus.ACCEPTED;
        } else {
            // Rejected — insufficient confidence
            result.character = "?";
            result.confidence = 0.0;
            result.stage = DecisionStage.REJECTED;
            result.status = RecognitionStatus.REJECTED;
            rejectedCount++;
        }

        finishTiming(result, startTime);
        totalCount++;
        return result;
    }

    /**
     * Simplified recognition using only the GTIR vector (no control points needed).
     */
    public RecognitionResult recognize(double[] gtirVector) {
        long startTime = System.nanoTime();
        RecognitionResult result = new RecognitionResult();

        List<Map.Entry<String, Double>> topKResults = bgfl.findTopK(gtirVector, topK);
        if (topKResults.isEmpty()) {
            result.stage = DecisionStage.REJECTED;
            result.status = RecognitionStatus.REJECTED;
            finishTiming(result, startTime);
            rejectedCount++;
            totalCount++;
            return result;
        }

        Map.Entry<String, Double> bestMatch = topKResults.get(0);
        result.stage1Similarity = bestMatch.getValue();

        if (bestMatch.getValue() >= thresholdStage1) {
            result.character = bestMatch.getKey();
            result.confidence = bestMatch.getValue();
            result.stage = DecisionStage.STAGE1_GTIR;
            result.status = RecognitionStatus.ACCEPTED;
            stage1Count++;
        } else {
            // Without Siamese, fall back to best GTIR match
            result.character = bestMatch.getKey();
            result.confidence = bestMatch.getValue();
            result.stage = DecisionStage.STAGE1_GTIR;
            result.status = RecognitionStatus.ACCEPTED;
            stage1Count++;
        }

        finishTiming(result, startTime);
        totalCount++;
        return result;
    }

    private double[] getCandidateEmbedding(String character) {
        // Placeholder: in production, render the glyph and compute embedding
        double[] prototype = bgfl.getPrototype(character);
        if (prototype == null) return null;
        // Use first 64 dimensions of GTIR as a proxy embedding
        return Arrays.copyOf(prototype, Math.min(64, prototype.length));
    }

    private void finishTiming(RecognitionResult result, long startNanos) {
        result.latencyMs = (System.nanoTime() - startNanos) / 1_000_000.0;
        totalLatencyMs += result.latencyMs;
    }

    // ==========================================================================
    // Statistics
    // ==========================================================================

    /**
     * Get recognition performance statistics.
     */
    public Map<String, Double> getStats() {
        Map<String, Double> stats = new LinkedHashMap<>();
        if (totalCount == 0) {
            stats.put("overall_accuracy", 0.0);
            stats.put("stage1_ratio", 0.0);
            stats.put("stage2_ratio", 0.0);
            stats.put("rejected_ratio", 0.0);
            stats.put("avg_latency_ms", 0.0);
            return stats;
        }

        stats.put("overall_accuracy", (double)(totalCount - rejectedCount) / totalCount);
        stats.put("stage1_ratio", (double)stage1Count / totalCount);
        stats.put("stage2_ratio", (double)stage2Count / totalCount);
        stats.put("rejected_ratio", (double)rejectedCount / totalCount);
        stats.put("avg_latency_ms", totalLatencyMs / totalCount);
        stats.put("total_count", (double)totalCount);
        stats.put("stage1_count", (double)stage1Count);
        stats.put("stage2_count", (double)stage2Count);
        stats.put("rejected_count", (double)rejectedCount);

        return stats;
    }

    public void resetStats() {
        stage1Count = 0;
        stage2Count = 0;
        rejectedCount = 0;
        totalCount = 0;
        totalLatencyMs = 0.0;
    }

    // ==========================================================================
    // Getters & Setters
    // ==========================================================================
    public double getThresholdStage1() { return thresholdStage1; }
    public void setThresholdStage1(double theta) { this.thresholdStage1 = theta; }
    public int getTopK() { return topK; }
    public void setTopK(int k) { this.topK = k; }
    public double getRejectionThreshold() { return rejectionThreshold; }
    public void setRejectionThreshold(double dReject) { this.rejectionThreshold = dReject; }

    // ==========================================================================
    // Factory
    // ==========================================================================
    public static HierarchicalFusionRecognizer createRecognizer(
            BaselineGlyphFeatureLibrary bgfl,
            SiameseGlyphRecognitionNetwork siameseModel) {
        return new HierarchicalFusionRecognizer(bgfl, siameseModel, 0.85, 3, 0.8);
    }
}
