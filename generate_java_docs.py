#!/usr/bin/env python3
"""
Generate Word documentation files for all 8 Java algorithm implementations (English Version).
Each document includes: overview, algorithm details, class structure,
core methods, parameters, and performance indicators.
"""
import os
import sys
sys.stdout.reconfigure(encoding='utf-8')
from docx import Document
from docx.shared import Pt, Inches, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH

output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'docs')
os.makedirs(output_dir, exist_ok=True)

docs_list = []

def create_doc(title_text, sections):
    """Create a Word document with standard formatting."""
    doc = Document()
    style = doc.styles['Normal']
    font = style.font
    font.name = 'Times New Roman'
    font.size = Pt(11)
    style.paragraph_format.space_after = Pt(6)

    doc.add_heading(title_text, 0)

    for level, heading, content in sections:
        doc.add_heading(heading, level=level)
        for para_text in content:
            p = doc.add_paragraph(para_text)
            p.style = doc.styles['Normal']

    return doc

def save_doc(filename, doc):
    filepath = os.path.join(output_dir, filename)
    doc.save(filepath)
    size_kb = os.path.getsize(filepath) / 1024
    print(f'Created: {filename} ({size_kb:.1f} KB)')
    return filepath


# =====================================================================
# Document 1: GTIR Feature Extractor
# =====================================================================
doc = Document()
style = doc.styles['Normal']
font = style.font
font.name = 'Times New Roman'
font.size = Pt(11)

doc.add_heading('GTIR Feature Extractor Java Implementation (GTIRFeatureExtractor.java)', 0)

doc.add_heading('1. Overview', level=1)
doc.add_paragraph(
    'This class implements the core innovation of the paper — the Glyph Topological '
    'Invariant Representation (GTIR), which extracts a 167-dimensional encoding '
    'of invariant features from glyph images of any font. The feature vector fuses '
    'three complementary mathematical feature families:\n\n'
    '• Bezier Curve Geometric Features (128-dim): arc length, curvature energy, control polygon area ratio\n'
    '• Hu Invariant Moments (7-dim): translation/rotation/scale invariant\n'
    '• Persistent Homology Topological Features (32-dim): 8-dim statistics + 8-dim bottleneck + 16-dim landscape\n\n'
    'Fusion weights (determined by 5-fold cross-validation): alpha=1.0, beta=2.5, gamma=1.8\n'
    'Component-weighted cosine similarity weights: w_b=0.35, w_h=0.35, w_p=0.30\n'
    'Processing time: 8.4+-1.2 ms/character (single-core CPU)'
)

doc.add_heading('2. Class Structure', level=1)
doc.add_paragraph(
    'Main Class: GTIRFeatureExtractor\n\n'
    'Inner Classes:\n'
    '• Point2D — 2D point representation (x, y coordinates)\n'
    '• BezierSegment — Cubic Bezier curve segment (P0, P1, P2, P3 control points)\n'
    '• PersistencePair — Persistent homology persistence pair (birth, death)\n'
    '• FiltrationResult — Vietoris-Rips filtration result (H0 and H1 persistence pair lists)\n'
    '• UnionFind — Union-Find data structure (for connected component tracking)'
)

doc.add_heading('3. Core Algorithm Methods', level=1)

doc.add_heading('3.1 Bezier Curve Geometric Features (128-dim)', level=2)
doc.add_paragraph(
    '• cubicBezier(t, P0, P1, P2, P3) — Compute Bezier curve point coordinates\n'
    '  B(t) = (1-t)^3*P0 + 3(1-t)^2*t*P1 + 3(1-t)*t^2*P2 + t^3*P3\n\n'
    '• bezierDerivative1(t, P0-P3) — First derivative (velocity vector)\n'
    '  B\'(t) = 3(1-t)^2*(P1-P0) + 6(1-t)*t*(P2-P1) + 3*t^2*(P3-P2)\n\n'
    '• bezierDerivative2(t, P0-P3) — Second derivative (acceleration vector)\n'
    '  B\'\'(t) = 6(1-t)*(P2-2*P1+P0) + 6*t*(P3-2*P2+P1)\n\n'
    '• arcLength(P0-P3) — Arc length computation (Simpson numerical integration)\n'
    '  l_i = integral_0^1 |B\'(t)| dt\n\n'
    '• curvatureEnergy(P0-P3) — Curvature energy\n'
    '  kappa_i = integral_0^1 |B\'\'(t)| dt\n\n'
    '• polygonArea(P0-P3) — Control polygon area (shoelace formula)\n'
    '• controlPolygonAreaRatio(P0-P3) — Scale-invariant shape descriptor\n'
    '  r_i = Area(P0P1P2P3) / l_i^2\n\n'
    '• bezierGeometricFeatures(segments, nClusters, clusterCenters) — '
    'Extract 128-dim Bezier geometric features: per-segment computation (arc length/curvature/area ratio) '
    '-> normalization -> Gaussian soft assignment -> L1-normalized histogram'
)

doc.add_heading('3.2 Hu Invariant Moments (7-dim)', level=2)
doc.add_paragraph(
    '• computeHuMoments(glyphImage[64][64]) — Compute 7 Hu invariant moments\n'
    '  Steps: (1) Compute image moments and centroid (2) Compute central moments mu_pq '
    '(3) Scale-normalized moments eta_pq (4) 7 Hu moments phi_1-phi_7 '
    '(5) Signed logarithm transform h_i = sign(phi_i)*log(1+|phi_i|)\n\n'
    '  Theoretical guarantee: Strictly invariant to translation, rotation, and uniform scaling\n'
    '  Standalone accuracy: 71.5%'
)

doc.add_heading('3.3 Persistent Homology Topological Features (32-dim)', level=2)
doc.add_paragraph(
    '• farthestPointSampling(points, nSamples) — Farthest point sampling\n'
    '  Downsample ~4096 foreground pixels to 200 representative points (O(np^2) -> O(200^2) tractable)\n\n'
    '• computeDistanceMatrix(points) — Euclidean distance matrix\n\n'
    '• vietorisRipsFiltration(points, epsilonMax, nSteps) — '
    'Vietoris-Rips complex filtration\n'
    '  H0: Track connected component merging events via Union-Find\n'
    '  H1: Approximate hole detection (1-cycles) via triangle filling\n\n'
    '• computePersistenceStatistics(filtration) — Persistence statistics (8-dim)\n'
    '  H0 and H1 each with 4 statistics: mean/max/sum/variance\n\n'
    '• computeBottleneckFeatures(pairs, refDiagrams) — Bottleneck distance (8-dim)\n'
    '  Distance between query diagram and 8 BGFL reference persistence diagrams\n\n'
    '• computePersistenceLandscapes(pairsH0, pairsH1) — Persistence landscapes (16-dim)\n'
    '  4 landscape functions x 2 resolution levels'
)

doc.add_heading('4. GTIR Feature Fusion', level=1)
doc.add_paragraph(
    '• extractGTIR(glyphImage, controlPoints, clusterCenters, refH0, refH1)\n'
    '  Extract complete 167-dimensional feature vector: v_g = [alpha*b_g || beta*h_g || gamma*p_g]\n\n'
    '• extractGTIRFromGlyph(glyphImage, controlPoints) — Convenience method\n'
    '  Automatically approximates Bezier segments from binary contours when control points not provided\n\n'
    '• gtirWeightedCosineSimilarity(v1, v2) — Component-weighted cosine similarity\n'
    '  sim(g1,g2) = w_b*cos(b1,b2) + w_h*cos(h1,h2) + w_p*cos(p1,p2)\n\n'
    '• cosineSimilarity(v1, v2) — Standard cosine similarity'
)

doc.add_heading('5. Performance Metrics', level=1)
doc.add_paragraph(
    '• GTIR single-character feature extraction time: 8.4 +- 1.2 ms (single-core CPU)\n'
    '• GTIR single-mode recognition accuracy: 97.2%\n'
    '• Persistent homology feature overhead: ~3.1 ms/character\n'
    '• Memory footprint: ~40 KB (60 classes x 167 dimensions x 8 bytes/double)\n'
    '• Feature dimension: 167 (128 + 7 + 32)\n'
    '• Java dependencies: Standard library only (java.util.*), no external dependencies'
)

assert len(doc.paragraphs) < 2000  # Sanity check
docs_list.append(('01_GTIR_Feature_Extractor_Java_Implementation.docx', doc))


# =====================================================================
# Document 2: BGFL Library
# =====================================================================
doc = Document()
style = doc.styles['Normal']
font = style.font
font.name = 'Times New Roman'
font.size = Pt(11)

doc.add_heading('BGFL Baseline Glyph Feature Library Java Implementation (BaselineGlyphFeatureLibrary.java)', 0)

doc.add_heading('1. Overview', level=1)
doc.add_paragraph(
    'This class implements the Baseline Glyph Feature Library (BGFL), '
    'serving as the reference knowledge base for Stage 1 fast GTIR matching. '
    'BGFL stores prototype GTIR vectors for 60 character classes, '
    'with each prototype computed as the centroid (mean) of GTIR features '
    'from glyphs rendered in 4 reference fonts.\n\n'
    'Character Class Composition (60 classes):\n'
    '• 10 digits: 0-9\n'
    '• 26 uppercase English letters: A-Z\n'
    '• 24 high-frequency Chinese characters: Xin, Zi, Jing, Yan, Li, Xue, Di, Zhi, Gong, Si, Hang, Ye, Zhi, Wei, Ming, Cheng, Yao, Qiu, Miao, Shu, Fu, Li, Dai, Yu\n\n'
    'Reference Fonts (4): SimSun, SimHei, KaiTi, Microsoft YaHei\n\n'
    'Storage footprint: ~40 KB (60 x 167 x 8 bytes/double ~= 80 KB actual)'
)

doc.add_heading('2. Class Structure', level=1)
doc.add_paragraph(
    'Main Class: BaselineGlyphFeatureLibrary (implements Serializable for persistence)\n\n'
    'Core Fields:\n'
    '• prototypes: Map<String, double[]> — Character -> prototype vector mapping\n'
    '• perFontVectors: Map<String, List<double[]>> — Character -> per-font GTIR vector list\n'
    '• referenceH0Diagrams / referenceH1Diagrams — Reference persistence diagrams (8 each)\n'
    '• clusterCenters: double[128][3] — Bezier cluster centers\n\n'
    'Constant Arrays:\n'
    '• DIGITS[10], UPPERCASE[26], CHINESE_CHARS[24], ALL_CHARACTERS[60]\n'
    '• REFERENCE_FONTS[4]'
)

doc.add_heading('3. Core Methods', level=1)
doc.add_paragraph(
    '• buildPrototype(char, gtirVectors) — Build prototype (centroid mean)\n'
    '  prototype = mean(v1, v2, ..., vn)\n\n'
    '• addCharacter(char, gtirVectors) — Add/update character class\n'
    '  Updates both perFontVectors and prototypes simultaneously\n\n'
    '• removeCharacter(char) — Remove character class\n\n'
    '• getPrototype(char) — Get prototype vector\n\n'
    '• getAllCharacters() — Get all registered character classes (sorted list)\n\n'
    '• getSimilarity(queryVector, char) — Compute component-weighted cosine similarity\n'
    '  between query vector and character prototype\n\n'
    '• findTopK(queryVector, k) — Return top-K most similar characters with similarity scores\n'
    '  Used for Stage 2 Siamese verification (K=3)\n'
    '  Uses Stream API for efficient sorting\n\n'
    '• getLibrarySize() — Get number of character classes in the library\n'
    '• getMemoryFootprint() — Estimate memory footprint in bytes\n\n'
    '• save(filepath) / load(filepath) — Java serialization persistence\n'
    '• initializeBGFL() — Factory method: creates empty BGFL (8 empty reference persistence diagrams\n'
    '  and 128x3 random cluster center initialization)\n\n'
    'GTIR extractor lazily loaded via getExtractor(), using transient modifier to avoid serialization'
)

doc.add_heading('4. Performance Metrics', level=1)
doc.add_paragraph(
    '• Storage size: ~80 KB (60 prototypes x 167-dim x 8 bytes/double)\n'
    '  Including perFontVectors: ~400 KB total\n'
    '• Single-character similarity query: O(60) ~= microseconds\n'
    '• Top-K query (K=3): Stream-based sorting ~= microseconds\n'
    '• Extensibility to larger character sets: HNSW approximate nearest neighbor index recommended\n'
    '  Estimated retrieval latency for full GB2312 set (6,763 classes): 8-12 ms\n'
    '• Serialization format: Java Object Serialization (.ser)'
)

docs_list.append(('02_BGFL_Baseline_Glyph_Feature_Library_Java_Implementation.docx', doc))


# =====================================================================
# Document 3: Siamese Network
# =====================================================================
doc = Document()
style = doc.styles['Normal']
font = style.font
font.name = 'Times New Roman'
font.size = Pt(11)

doc.add_heading('Siamese Deep Glyph Recognition Network Java Implementation (SiameseGlyphRecognitionNetwork.java)', 0)

doc.add_heading('1. Overview', level=1)
doc.add_paragraph(
    'This class implements the second core innovation of the paper — a deep glyph recognition network '
    'based on Siamese contrastive learning. '
    'Two weight-sharing CNN branches independently map 64x64x1 glyph images into 64-dimensional '
    'Euclidean embedding space, where L2 distance corresponds to glyph dissimilarity.\n\n'
    'Design Decision — Why CNN over Vision Transformer (ViT):\n'
    '(i) CNN\'s translation equivariance and lower data requirements are superior for small datasets (18,000 pairs)\n'
    '(ii) 64x64 single-channel glyph images lack the multi-scale semantic content optimized for ViTs\n'
    '(iii) Compact CNN (1.25M parameters) supports CPU deployment'
)

doc.add_heading('2. Network Architecture', level=1)

doc.add_heading('2.1 CNN Backbone', level=2)
doc.add_paragraph(
    '4 sequential convolutional blocks (Conv2D -> BatchNorm -> ReLU -> MaxPool2x2):\n'
    '• Block 1: 1->32 channels, 3x3 conv, 2x2 pooling -> 32x32x32\n'
    '• Block 2: 32->64 channels, 3x3 conv, 2x2 pooling -> 16x16x64\n'
    '• Block 3: 64->128 channels, 3x3 conv, 2x2 pooling -> 8x8x128\n'
    '• Block 4: 128->256 channels, 3x3 conv, 2x2 pooling -> 4x4x256\n'
    'Global Average Pooling (AdaptiveAvgPool2d) -> 256-dim feature vector\n\n'
    'Projection Head: 256 -> FC(128) -> BatchNorm -> ReLU -> Dropout -> FC(64) '
    '-> L2 Normalization\n\n'
    'Total trainable parameters: ~1.25M\n'
    'Weight initialization: He initialization (optimized for ReLU), random seed 42'
)

doc.add_heading('2.2 Weight Container Classes (Inner Classes)', level=2)
doc.add_paragraph(
    '• ConvWeights — 4D tensor weights [outC][inC][kH][kW] + bias[outC]\n'
    '• FCWeights — 2D fully-connected weights [outDim][inDim] + bias[outDim]\n'
    '• BatchNormParams — Batch normalization parameters\n'
    '  Contains gamma(scale), beta(shift), runningMean, runningVar (momentum 0.9)'
)

doc.add_heading('2.3 Contrastive Loss Function', level=2)
doc.add_paragraph(
    'contrastiveLoss(emb1, emb2, label):\n'
    'L(y, d) = 1/2*[y*d^2 + (1-y)*max(0, m-d)^2]\n\n'
    'Where: d = ||emb1-emb2||_2 (Euclidean distance)\n'
    'y in {0,1}: 1 = same character, 0 = different characters\n'
    'm = 1.0 (distance margin)\n\n'
    'This loss directly optimizes the glyph topological invariance condition (Definition 3 in paper):\n'
    '• Same character pairs -> pull closer (minimize d^2)\n'
    '• Different character pairs -> push apart beyond margin (penalize only when d < m)'
)

doc.add_heading('3. Forward Propagation', level=1)
doc.add_paragraph(
    '• forwardOne(glyphImage[64][64], training) -> double[64] embedding vector\n'
    '  Complete forward propagation pipeline:\n'
    '  (1) Format conversion [H][W] -> [C][H][W] (single channel)\n'
    '  (2) 4 Conv->BN->ReLU->MaxPool blocks\n'
    '  (3) Global average pooling -> 256-dim features\n'
    '  (4) FC projection 256->128->64-dim -> L2 normalization\n\n'
    '• forward(img1, img2, training) -> double[2][64]\n'
    '  Forward pass for a pair of images, returns two embedding vectors\n\n'
    '• getEmbedding(img) -> double[64]\n'
    '  Inference mode: eval + no_grad, returns L2-normalized embedding\n\n'
    '• euclideanDistance(emb1, emb2) — Compute Euclidean distance\n\n'
    'Manual Implementation of Forward Propagation Operations:\n'
    '• conv2d(input, convWeights, stride, padding) — Standard convolution with padding\n'
    '• maxPool2d(input) — 2x2 max pooling (stride 2)\n'
    '• batchNormAndReLU(input, bnParams, training) — BN + ReLU (updates running stats during training)\n'
    '• globalAvgPool(input) — Global average pooling\n'
    '• fcLayer(input, fcWeights) — Fully-connected layer'
)

doc.add_heading('4. Data Augmentation', level=1)
doc.add_paragraph(
    'Inner class GlyphAugmentation provides training-time data augmentation:\n'
    '• randomRotation — Random rotation (+-8 deg)\n'
    '• randomScaling — Random anisotropic scaling (0.85-1.15x)\n'
    '• addGaussianNoise — Additive Gaussian noise (sigma=0.02)\n'
    '• apply — Random combination of augmentations (probabilities: rotation 70%/scaling 70%/noise 50%)\n\n'
    'Uses bilinear interpolation (bilinearInterpolate) for resampling'
)

doc.add_heading('5. Training Configuration & Inference Performance', level=1)
doc.add_paragraph(
    'Training Configuration:\n'
    '• Training data: 18,000 pairs (60 classes x 15 fonts)\n'
    '• Font-level hierarchical data partitioning (same fonts in same split)\n'
    '• Train/Validation/Test = 60:15:25\n'
    '• Optimizer: Adam (lr=1e-3), StepLR (decay 0.5 every 20 epochs)\n'
    '• Batch size: 64, Epochs: 50, Early stopping patience: 10\n'
    '• Convergence time: ~23.5 minutes (NVIDIA Tesla V100 GPU)\n\n'
    'Inference Performance:\n'
    '• GPU: 12.5 ms/character (Tesla V100)\n'
    '• CPU: 38 +- 5 ms/character (Xeon E5-2680 v4)\n'
    '• Embedding dimension: 64 (compact and efficient)\n\n'
    'Note: This pure Java implementation is suitable for CPU inference. For GPU acceleration '
    'in production, consider integrating with DeepLearning4J (DL4J) or TensorFlow Java.'
)

docs_list.append(('03_Siamese_Deep_Glyph_Recognition_Network_Java_Implementation.docx', doc))


# =====================================================================
# Document 4: Hierarchical Fusion
# =====================================================================
doc = Document()
style = doc.styles['Normal']
font = style.font
font.name = 'Times New Roman'
font.size = Pt(11)

doc.add_heading('Hierarchical Fusion Decision Mechanism Java Implementation (HierarchicalFusionRecognizer.java)', 0)

doc.add_heading('1. Overview', level=1)
doc.add_paragraph(
    'This class implements a hierarchical fusion decision architecture inspired by dual-process cognitive theory — '
    'integrating fast GTIR matching (System 1 intuition) with deep Siamese verification '
    '(System 2 deliberative reasoning) into a computationally efficient two-stage glyph recognition pipeline.\n\n'
    'Decision Flow:\n'
    'Stage 1 (Fast GTIR Intuition):\n'
    '  1. Extract 167-dim GTIR from unknown encrypted glyph\n'
    '  2. Compare with 60 BGFL prototypes via component-weighted cosine similarity\n'
    '  3. If max_similarity >= theta (0.85) -> accept Stage 1 result immediately\n'
    '  4. Performance: 2.1 ms/character, resolves ~92% of queries at this stage\n\n'
    'Stage 2 (Deliberate Siamese Verification):\n'
    '  1. Pair unknown glyph with Top-K (K=3) BGFL candidates\n'
    '  2. Forward each pair through Siamese network -> embedding distance\n'
    '  3. Select candidate with minimum Euclidean distance\n'
    '  4. If min_distance < d_reject (0.8) -> accept; otherwise mark UNRECOGNIZED\n'
    '  5. Performance: 12.5 ms/character, ~8% of queries escalate to this stage\n\n'
    'Weighted average latency: 0.92x2.1 + 0.08x12.5 = 3.5 ms/character\n'
    '3.6x speedup vs. routing all queries through Siamese only'
)

doc.add_heading('2. Key Data Structures', level=1)
doc.add_paragraph(
    'Enums:\n'
    '• DecisionStage: STAGE1_GTIR, STAGE2_SIAMESE, REJECTED\n'
    '• RecognitionStatus: ACCEPTED, REJECTED, UNRECOGNIZED\n\n'
    'RecognitionResult Class:\n'
    '• character: Recognized character ("?" indicates unrecognized)\n'
    '• confidence: Confidence score [0,1]\n'
    '• stage: Decision stage\n'
    '• status: Recognition status\n'
    '• latencyMs: Recognition latency (milliseconds)\n'
    '• stage1Similarity: GTIR similarity from Stage 1\n'
    '• stage2Distance: Siamese embedding distance from Stage 2'
)

doc.add_heading('3. Core Methods', level=1)
doc.add_paragraph(
    '• recognize(glyphImage, controlPoints) -> RecognitionResult\n'
    '  Complete two-stage hierarchical recognition pipeline:\n'
    '  (1) Extract query GTIR vector\n'
    '  (2) BGFL Top-K matching\n'
    '  (3) Check Stage 1 threshold -> if passed, return directly\n'
    '  (4) Siamese verification of Top-K candidates\n'
    '  (5) Check Stage 2 rejection threshold -> return best match or "?"\n\n'
    '• recognize(gtirVector) -> RecognitionResult\n'
    '  Simplified version: GTIR-only (no glyph image needed), suitable for feature-only scenarios\n\n'
    '• getStats() -> Map<String, Double>\n'
    '  Get recognition statistics: overall accuracy, Stage 1/2/rejection ratios, average latency'
)

doc.add_heading('4. Key Parameters & Tuning', level=1)
doc.add_paragraph(
    'theta (Stage 1 threshold) controls accuracy-latency tradeoff:\n'
    '• theta=0.80: Accuracy 99.45%, latency 4.7 ms/char (+35%)\n'
    '• theta=0.85 (paper\'s chosen value): Accuracy 99.4%, latency 3.5 ms/char (Pareto optimal knee point)\n'
    '• theta=0.90: Accuracy 99.1%, latency 2.8 ms/char (-20%)\n\n'
    'K=3 (Number of Stage 2 candidates)\n'
    'd_reject=0.8 (Stage 2 rejection threshold)\n\n'
    'GTIR-Siamese Complementarity (Paper Ablation Study):\n'
    '• 78.6% of GTIR-only errors are correctly corrected by Siamese\n'
    '• 18.2% of Siamese-only errors are correctly corrected by GTIR\n'
    '• Overlapping errors: only 0.6%, explaining why fusion significantly outperforms either system alone'
)

doc.add_heading('5. Factory Methods', level=1)
doc.add_paragraph(
    '• HierarchicalFusionRecognizer(bgfl, siameseModel, theta, K, dReject)\n'
    '  Full-parameter constructor\n\n'
    '• HierarchicalFusionRecognizer(bgfl, siameseModel)\n'
    '  Convenience constructor with default parameters (theta=0.85, K=3, dReject=0.8)\n\n'
    '• createRecognizer(bgfl, siameseModel)\n'
    '  Static factory method returning a pre-configured recognizer instance'
)

docs_list.append(('04_Hierarchical_Fusion_Decision_Mechanism_Java_Implementation.docx', doc))


# =====================================================================
# Document 5: Q-Learning Scheduler
# =====================================================================
doc = Document()
style = doc.styles['Normal']
font = style.font
font.name = 'Times New Roman'
font.size = Pt(11)

doc.add_heading('Q-Learning Adaptive Request Scheduler Java Implementation (QLearningAdaptiveScheduler.java)', 0)

doc.add_heading('1. Overview', level=1)
doc.add_paragraph(
    'This class implements a reinforcement learning-based adaptive crawler request scheduler. '
    'It formulates crawler request scheduling as a finite-state Markov Decision Process (MDP) '
    'and applies tabular Q-Learning to learn an adaptive scheduling policy that balances '
    'data throughput and anti-crawling evasion in adversarial web environments. '
    'The scheduler is tightly coupled with the glyph recognition subsystem: '
    'per-page GTIR confidence serves as an additional dimension of MDP state, '
    'enabling recognition-scheduling closed-loop optimization.'
)

doc.add_heading('2. MDP Formulation', level=1)

doc.add_heading('2.1 State Space', level=2)
doc.add_paragraph(
    '7 Observable Dimensions (discretized by StateEncoder class):\n'
    '• t_h: current hour [0,23] — 24 discrete bins\n'
    '• n_req: number of requests in last 5 minutes — 10 bins\n'
    '• r_succ: success rate [0,1] — 10 bins\n'
    '• d_p50: median response latency (ms) — 8 bins\n'
    '• r_captcha: CAPTCHA trigger rate [0,1] — 5 bins\n'
    '• c_block: cumulative blocks count — 5 bins\n'
    '• c_bar_gtir: per-page GTIR confidence mean — 5 bins\n\n'
    'Theoretical state count after discretization: ~2.4x10^6, effective: ~3x10^4 (many combinations invalid)\n'
    'Uses prime-based hashing for compact encoding'
)

doc.add_heading('2.2 Action Space & Reward Function', level=2)
doc.add_paragraph(
    'Action Space A = {500, 1000, 2000, 5000, 10000} ms (5 discrete request intervals)\n\n'
    'Reward Function:\n'
    'r(s,a) = r_succ - lambda_1*r_captcha - lambda_2*penalty_latency\n'
    'lambda_1=2.0, lambda_2=0.01\n'
    'penalty_latency = max(0, d_p50 - 3000)/1000\n'
    '(only penalizes latency exceeding 3 seconds)\n\n'
    'This reward function directly encodes the utility function of a data collector in adversarial environments:\n'
    'rewards high success rates, penalizes CAPTCHA triggers and excessive latency'
)

doc.add_heading('2.3 Q-Learning Algorithm', level=2)
doc.add_paragraph(
    'Q(s_t, a_t) <- Q(s_t, a_t) + eta*[r_{t+1} + gamma*max_a Q(s_{t+1}, a) - Q(s_t, a_t)]\n\n'
    '• Learning rate eta=0.1, discount factor gamma=0.95\n'
    '• epsilon-greedy exploration: epsilon decays from 0.3 to 0.05 (decay rate 0.995/episode)\n'
    '• Optimistic initialization: all Q-values initialized to 1.0 (encourages exploration)\n'
    '• Q-table size: ~30,000 states x 5 actions ~= 150,000 entries ~= 600 KB\n'
    '• Convergence: ~287 episodes (TD error < 0.01)\n\n'
    'Inner Classes:\n'
    '• EnvironmentalState — Environmental state container (7 fields)\n'
    '• StateEncoder — State discretization encoder (prime hashing)\n'
    '• TokenBucketRateLimiter — Token bucket rate limiter'
)

doc.add_heading('3. Four Operational Modes', level=1)
doc.add_paragraph(
    'The learned policy induces four emergent operational modes:\n\n'
    '1. EXPLORATION: epsilon>0.2, collecting environmental statistics\n'
    '2. EXPLOITATION: Greedy actions maximizing throughput\n'
    '   Conditions: successRate>0.85, captchaRate<0.02, gtirConfidence>0.90\n'
    '3. EVASION: Conservative actions (10000ms)\n'
    '   Trigger: captchaRate>0.1 or cumulativeBlocks>=3\n'
    '4. RECOVERY: Gradual acceleration 5000->2000->1000ms\n'
    '   Condition: after exiting EVASION, stepwise return to normal rate\n\n'
    'State transitions include hysteresis mechanism to prevent rapid oscillation'
)

doc.add_heading('4. Token Bucket Rate Limiter', level=1)
doc.add_paragraph(
    'Inner Class TokenBucketRateLimiter:\n'
    '• maxTokens: Maximum tokens (= maxConcurrentConnections, default 4)\n'
    '• tokens: Current token count\n'
    '• refillRate: Refill rate (tokens/ms, dynamically adjusted by Q-Learning decisions)\n'
    '• consume() -> boolean: Attempts to consume one token, returns whether request is allowed\n'
    '• timeUntilAvailable() -> long: Predicts wait time (ms) until next token becomes available\n'
    '• setRefillRate(rate): Dynamically adjusts refill rate\n\n'
    'Classic token bucket algorithm implementation, refills tokens proportionally to elapsed time on each refill()'
)

doc.add_heading('5. Persistence', level=1)
doc.add_paragraph(
    '• save(filepath): Fully serializes Q-table, state encoder, operational mode,\n'
    '  exploration parameters to .ser file\n'
    '• load(filepath): Deserializes and restores scheduler state\n'
    '• createScheduler(): Static factory method creating scheduler with default parameters\n\n'
    'Serialization enables resume training and cross-session deployment'
)

docs_list.append(('05_QLearning_Adaptive_Request_Scheduler_Java_Implementation.docx', doc))


# =====================================================================
# Document 6: Data Collector
# =====================================================================
doc = Document()
style = doc.styles['Normal']
font = style.font
font.name = 'Times New Roman'
font.size = Pt(11)

doc.add_heading('Web Data Collection Layer Java Implementation (WebDataCollector.java)', 0)

doc.add_heading('1. Overview', level=1)
doc.add_paragraph(
    'This class implements Layer 2 of the system architecture — the Data Collection Layer. '
    'It orchestrates HTTP request dispatch through a modular pipeline '
    '(Request Scheduler -> IP Proxy Rotator -> Browser Fingerprint Manager -> Rate Limiter), '
    'serving as the primary target of platform anti-crawling defenses '
    'and directly executing scheduling decisions from the Q-Learning module.'
)

doc.add_heading('2. Core Components', level=1)

doc.add_heading('2.1 IP Proxy Rotator', level=2)
doc.add_paragraph(
    'ProxyEntry Inner Class:\n'
    '• address/port: Proxy address\n'
    '• successRate: EMA-smoothed success rate (alpha=0.1)\n'
    '• avgResponseTime: EMA-smoothed average response time\n'
    '• consecutiveFailures: Consecutive failure count\n'
    '• cooldownUntil: Cooldown period end timestamp (3 consecutive failures -> 5 minute cooldown)\n\n'
    'IPProxyRotator:\n'
    '• addProxy/removeProxy: Dynamic proxy pool management\n'
    '• selectProxy(): Weighted random selection (weight = successRate+0.1, Laplace smoothing)\n'
    '  Returns only available proxies (not in cooldown)\n'
    '• getActiveCount(): Get current number of active proxies'
)

doc.add_heading('2.2 Browser Fingerprint Manager', level=2)
doc.add_paragraph(
    '• 5 User-Agent strings rotation (Chrome/Edge/Firefox/Safari/Linux Chrome)\n'
    '• 6 screen resolutions (1920x1080 down to 1680x1050)\n'
    '• 4 WebGL renderer strings (NVIDIA/Intel/AMD GPU)\n\n'
    '• getNextUserAgent(): Rotating UA acquisition\n'
    '• getNextResolution(): Rotating resolution acquisition\n'
    '• getRandomWebGLRenderer(): Random GPU information\n'
    '• buildHeaders(referer): Builds complete HTTP request headers (12 standard header fields)\n'
    '  Includes Sec-Fetch-* headers for modern browser behavior simulation'
)

doc.add_heading('2.3 Web Data Collector', level=2)
doc.add_paragraph(
    'Core Methods:\n'
    '• collectPage(url, extraHeaders) -> String:\n'
    '  Complete single-page collection flow: wait for token -> consume token -> select proxy -> '
    'build headers -> send request -> record metrics -> update environment state\n\n'
    '• startCollectionCampaign(configs, parseCallback) -> List<Map>:\n'
    '  Runs multi-platform, multi-category collection campaign. Iterates pages per configuration,\n'
    '  invokes parseCallback for real-time parsing on each successful page\n\n'
    '• updateEnvironmentalState(): Computes environmental metrics from sliding window\n'
    '  of last 50 requests over 5 minutes\n\n'
    '• detectCaptcha(content): Detects CAPTCHA challenges\n'
    '  (CAPTCHA/verification code/geetest/human verification)\n'
    '• detectBlock(content): Detects IP blocks\n'
    '  (IP blocked/access denied/access denied/too many requests)'
)

doc.add_heading('3. Data Models', level=1)
doc.add_paragraph(
    'Enums:\n'
    '• Platform: BOSS_ZHIPIN, LIEPIN, JOB51 (with domain)\n'
    '• JobCategory: TECHNOLOGY, FINANCE, HEALTHCARE, EDUCATION, MANUFACTURING\n\n'
    'CollectionConfig Class:\n'
    '• platform, jobCategory, city, maxPages(500), durationDays(7)\n\n'
    'RequestMetrics Class:\n'
    '• url, statusCode, responseTimeMs, success/captcha/blocked flags\n'
    '• contentLength, gtirConfidence, timestamp\n\n'
    'Sliding Window: Maximum 1000 request metrics retained'
)

doc.add_heading('4. Collection Protocol & Monitoring', level=1)
doc.add_paragraph(
    'Collection Protocol (from paper):\n'
    '• Target Platforms: BOSS Zhipin / Liepin / 51job\n'
    '• Job Categories: Technology/Finance/Healthcare/Education/Manufacturing\n'
    '• Cities: Beijing/Shanghai/Shenzhen/Hangzhou\n'
    '• Collection Period: December 2025 – February 2026\n'
    '• 20 independent tasks x 7 days = 140 task-days\n'
    '• Max concurrent connections: 4, Min request interval: 500ms\n\n'
    'Monitoring Metrics (getCollectionStats()):\n'
    '• Total requests / Successful pages / Block count / CAPTCHA count\n'
    '• Collection rate (pages/minute)\n'
    '• IP block rate, CAPTCHA trigger rate\n'
    '• Active proxy count'
)

docs_list.append(('06_Web_Data_Collection_Layer_Java_Implementation.docx', doc))


# =====================================================================
# Document 7: Parse Fallback & QA
# =====================================================================
doc = Document()
style = doc.styles['Normal']
font = style.font
font.name = 'Times New Roman'
font.size = Pt(11)

doc.add_heading('Multi-Level Parse Fallback & Data Quality Assurance Java Implementation (MultiLevelParseFallback.java)', 0)

doc.add_heading('1. Overview', level=1)
doc.add_paragraph(
    'This class implements Layer 4 of the system architecture — the Data Processing and Quality Assurance Layer. '
    'After font decryption, it applies a three-tier parse fallback strategy for robust information extraction, '
    'followed by a four-layer data quality assurance pipeline that elevates data pass rate from ~65% to >90%.'
)

doc.add_heading('2. Data Structures', level=1)
doc.add_paragraph(
    'FieldDefinition:\n'
    '• name: Field name\n'
    '• required: Whether field is required\n'
    '• cssSelectors: Tier 1 CSS selector list\n'
    '• xpathExpressions: Tier 2 XPath expression list\n'
    '• vipsBlockType: Tier 3 VIPS visual block type\n\n'
    'ExtractedRecord:\n'
    '• fields: Map<String, String> — Extracted field values\n'
    '• sourceUrl, gtirConfidence, parseStrategy, timestamp\n'
    '• recordKey: Composite key (Company+Job Title+Location) for version management\n'
    '• version: Temporal version number\n\n'
    'Predefined 18 Recruitment Extraction Fields (RECRUITMENT_FIELDS):\n'
    '• 7 Required: job_title, salary_range, company_name, location, '
    'job_description, posting_date, job_category\n'
    '• 11 Optional: experience_requirement, education_requirement, '
    'benefits, etc.'
)

doc.add_heading('3. Three-Tier Parse Fallback Strategy', level=1)

doc.add_heading('3.1 Tier 1: CSS Selector (CSSSelectorParser)', level=2)
doc.add_paragraph(
    '• extract(html, field) -> String:\n'
    '  Iterates through the field\'s cssSelectors list, attempts selector matching in order\n'
    '  Returns first non-empty result\n'
    '• Resolves >95% of parsing requests\n'
    '• Production integration: Jsoup.parse(html).selectFirst(selector)'
)

doc.add_heading('3.2 Tier 2: XPath Expression (XPathParser)', level=2)
doc.add_paragraph(
    '• extract(html, field) -> String:\n'
    '  Iterates through the field\'s xpathExpressions list\n'
    '  Only retries for fields where Tier 1 failed (avoid redundant parsing)\n'
    '• Production integration: javax.xml.xpath'
)

doc.add_heading('3.3 Tier 3: VIPS Visual Layout Analysis (VIPSParser)', level=2)
doc.add_paragraph(
    '• Vision-based Page Segmentation\n'
    '• Structure-independent ultimate fallback\n'
    '• Algorithm Steps:\n'
    '  (1) Detect horizontal/vertical separators (gaps, lines, color changes)\n'
    '  (2) Recursively split into sub-blocks\n'
    '  (3) Assign semantic labels based on position, size, and content\n'
    '  (4) Match visual block labels to field definitions for data extraction\n'
    '• Reference: Cai et al. (2003) VIPS algorithm'
)

doc.add_heading('4. Four-Layer Data Quality Assurance', level=1)

doc.add_heading('4.1 Layer 1: Deduplication', level=2)
doc.add_paragraph(
    '• Exact deduplication: MD5 hash of field values, LinkedHashSet maintained (10K sliding window)\n'
    '• Fuzzy deduplication: SimHash fingerprint -> Hamming distance <= 3 deemed duplicate\n'
    '• computeMD5 / computeSimHash / hammingDistance helper methods'
)

doc.add_heading('4.2 Layer 2: Field Completeness Validation', level=2)
doc.add_paragraph(
    '• validateCompleteness(record) -> List of missing fields\n'
    '• Checks that all required fields exist and are non-empty\n'
    '• Incomplete records marked as "missing_{field_name}"'
)

doc.add_heading('4.3 Layer 3: Cross-Field Semantic Consistency', level=2)
doc.add_paragraph(
    '• validateConsistency(record) -> List of conflict issues\n'
    '• Salary range: Minimum salary < Maximum salary\n'
    '• Experience-education consistency: Junior high school education should not require 10+ years experience\n'
    '• City name validation: checks against list of 14 known Chinese cities'
)

doc.add_heading('4.4 Layer 4: Temporal Version Management', level=2)
doc.add_paragraph(
    '• manageVersions(record): Group by composite key -> Temporal sorting -> Incremental version assignment\n'
    '• Keeps only the latest version for each composite key\n'
    '• Detects data updates (same job posting collected at different times)'
)

doc.add_heading('5. Batch Processing & Statistics', level=1)
doc.add_paragraph(
    '• processBatch(records) -> Filtered records list\n'
    '  Sequentially processes through Layers 1->2->3->4, counts filtered by each layer\n\n'
    '• getStrategyStats() -> Parse strategy distribution (CSS/XPATH/VIPS/FAILED counts)\n'
    '• getQualityReport() -> Quality assurance system report\n\n'
    'Factory Methods:\n'
    '• createParser() -> Returns pre-configured MultiLevelParseFallback instance\n'
    '• getQualityAssurance() -> Gets associated DataQualityAssurance instance'
)

docs_list.append(('07_MultiLevel_Parse_Fallback_and_Data_Quality_Assurance_Java_Implementation.docx', doc))


# =====================================================================
# Document 8: Main Pipeline
# =====================================================================
doc = Document()
style = doc.styles['Normal']
font = style.font
font.name = 'Times New Roman'
font.size = Pt(11)

doc.add_heading('Main Integration Pipeline Java Implementation (FontDecryptionPipeline.java)', 0)

doc.add_heading('1. Overview', level=1)
doc.add_paragraph(
    'This class is the main controller of the entire system, integrating all 7 functional modules '
    'into an end-to-end pipeline. It implements the four-layer architecture proposed in the paper:\n\n'
    'Layer 1: Target Web Platforms (BOSS Zhipin / Liepin / 51job)\n'
    'Layer 2: Data Collection Layer (HTTP + proxy rotation + fingerprint spoofing + rate limiting)\n'
    'Layer 3: Anti-Crawling & Font Decryption Core (GTIR + Siamese + Hierarchical Fusion)\n'
    'Layer 4: Data Processing & Quality Assurance Layer (Parse Fallback + QA filtering)\n\n'
    'Side Module A: Q-Learning Adaptive Scheduler\n'
    'Side Module B: BGFL Baseline Glyph Feature Library'
)

doc.add_heading('2. Configuration System (PipelineConfig)', level=1)
doc.add_paragraph(
    'Complete Pipeline Configuration Inner Class:\n'
    '• Platform settings: targetPlatforms (3 platforms), jobCategories (5 categories), '
    'cities (4 cities)\n'
    '• Collection parameters: maxPagesPerTask(500), taskDurationDays(7), numTasks(20)\n'
    '• Recognition parameters: stage1Threshold(0.85), siameseTopK(3), '
    'rejectionThreshold(0.8)\n'
    '• Scheduling parameters: minInterRequestMs(500), maxConcurrentConnections(4)\n'
    '• Output settings: outputDir, modelDir, logFile\n\n'
    'All parameters use paper default values'
)

doc.add_heading('3. Initialization Flow', level=1)
doc.add_paragraph(
    'initializeComponents() method automatically completes the following initialization:\n'
    '1. BGFL Feature Library — loads from models/bgfl.ser or creates new\n'
    '2. Siamese Network — loads from models/siamese_model.ser or creates new\n'
    '3. HierarchicalFusionRecognizer — Integrates GTIR+Siamese hierarchical recognizer\n'
    '4. Q-Learning Scheduler — loads from models/q_scheduler.ser or creates new\n'
    '5. TokenBucketRateLimiter — created according to configuration parameters\n'
    '6. IPProxyRotator + BrowserFingerprintManager — anti-crawling components\n'
    '7. WebDataCollector — Data collector (integrates above components)\n'
    '8. MultiLevelParseFallback + DataQualityAssurance — Parsing and quality control\n\n'
    'All components use lazy initialization and transient modifiers to optimize serialization performance'
)

doc.add_heading('4. Core Workflows', level=1)

doc.add_heading('4.1 Page Decoding (decodePage)', level=2)
doc.add_paragraph(
    'Decodes encrypted font regions in an HTML page:\n'
    '1. Extract glyph images for PUA code points in each encrypted region\n'
    '2. Sequentially recognize each through HierarchicalFusionRecognizer (GTIR+Siamese)\n'
    '3. Replace PUA code points with recognized standard characters\n'
    '4. Return human-readable HTML content'
)

doc.add_heading('4.2 Page Processing (processPage)', level=2)
doc.add_paragraph(
    'Complete single-page processing pipeline:\n'
    'decodePage -> MultiLevelParser.extract -> Return ExtractedRecord\n'
    'Simultaneously updates GTIR confidence for recognition-scheduling closed-loop integration'
)

doc.add_heading('4.3 Collection Campaign (collectAndProcess)', level=2)
doc.add_paragraph(
    'Runs complete multi-platform collection campaign:\n'
    '• 20 independent tasks x 7 days, systematic rotation across platforms/categories/cities\n'
    '• Real-time font decryption, Q-Learning adaptive scheduling\n'
    '• Four-tier QA filtering, prints QA pass rate'
)

doc.add_heading('5. Evaluation & Reporting', level=1)
doc.add_paragraph(
    '• evaluateDecodingAccuracy(samples, groundTruth):\n'
    '  Evaluates character-level decoding accuracy, supports per-character class precision analysis\n\n'
    '• generateReport() -> Map<String, Object>:\n'
    '  Generates comprehensive system performance report containing all 8 evaluation metrics from the paper:\n'
    '  (1) Character-level decoding accuracy (2) Hierarchical routing statistics (3) Latency metrics\n'
    '  (4) Collection efficiency (pages/min) (5) IP block rate (6) CAPTCHA trigger rate\n'
    '  (7) Q-Learning convergence status (8) Data quality pass rate\n\n'
    '• saveReport(report, filepath): Saves report as JSON format\n'
    '• exportRecords(records, format): Exports records as JSON or CSV'
)

doc.add_heading('6. Main Entry Point', level=1)
doc.add_paragraph(
    'main(String[] args) — Java application entry:\n'
    '1. Create PipelineConfig (default parameters)\n'
    '2. Initialize FontDecryptionPipeline\n'
    '3. Print component status (BGFL class count, Siamese parameters)\n'
    '4. Generate and print system report\n'
    '5. Output expected performance metrics\n\n'
    'Execution Commands:\n'
    '  mvn compile exec:java -Dexec.mainClass="com.gtir.FontDecryptionPipeline"\n'
    '  or\n'
    '  java -cp target/classes com.gtir.FontDecryptionPipeline'
)

doc.add_heading('7. Expected Performance (Paper Validation Results)', level=1)
doc.add_paragraph(
    'Experimental validation across 3 major job platforms (BOSS Zhipin/Liepin/51job), '
    '5 job categories, 4 cities, over a 2-month collection period (1,987 valid samples):\n\n'
    '• Character-level decoding accuracy: 99.4%\n'
    '• Zero-shot cross-platform generalization: 88.7-91.2%\n'
    '• After 5-shot fine-tuning: 96.5-97.8%\n'
    '• Collection efficiency gain: 52.0% (18.7 vs 12.3 pages/min)\n'
    '• IP block rate reduction: 82.1% (2.4% vs 13.4%)\n'
    '• CAPTCHA rate reduction: 85.1% (1.1% vs 7.4%)\n'
    '• Average latency: 3.5 ms/character\n'
    '• Statistical significance: p<0.001 (Bonferroni corrected), Cohen d>2.5 (very large effect size)'
)

docs_list.append(('08_Main_Integration_Pipeline_Java_Implementation.docx', doc))


# =====================================================================
# Save all documents
# =====================================================================
print("=" * 70)
print("Generating Java Algorithm Documentation (English Version)...")
print("=" * 70)

for idx, (filename, doc_obj) in enumerate(docs_list, 1):
    filepath = os.path.join(output_dir, filename)
    doc_obj.save(filepath)
    size_kb = os.path.getsize(filepath) / 1024
    print(f'[{idx}/8] Created: {filename} ({size_kb:.1f} KB)')

print(f'\nAll 8 Word documents saved to: {os.path.abspath(output_dir)}')
print('Done!')