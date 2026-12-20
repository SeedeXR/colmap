// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "colmap/feature/types.h"
#include "colmap/sensor/bitmap.h"

#include <memory>

namespace colmap {

struct SiftExtractionOptions;
struct AlikedExtractionOptions;
struct LomaExtractionOptions;

struct FeatureExtractionTypeOptions {
  explicit FeatureExtractionTypeOptions();

  std::shared_ptr<SiftExtractionOptions> sift;
  std::shared_ptr<AlikedExtractionOptions> aliked;
  std::shared_ptr<LomaExtractionOptions> loma;

  FeatureExtractionTypeOptions(const FeatureExtractionTypeOptions& other);
  FeatureExtractionTypeOptions& operator=(
      const FeatureExtractionTypeOptions& other);
  FeatureExtractionTypeOptions(FeatureExtractionTypeOptions&& other) = default;
  FeatureExtractionTypeOptions& operator=(
      FeatureExtractionTypeOptions&& other) = default;
};

struct FeatureExtractionOptions : public FeatureExtractionTypeOptions {
  explicit FeatureExtractionOptions(
      FeatureExtractorType type = FeatureExtractorType::SIFT);

  FeatureExtractorType type = FeatureExtractorType::SIFT;

  // Maximum image size, otherwise image will be down-scaled.
  // If max_image_size is non-positive, the appropriate size is selected
  // automatically based on the extractor type.
  int max_image_size = -1;

  // Number of threads for feature extraction.
  int num_threads = -1;

  // Soft upper bound on resident memory (in GiB) for CPU feature extraction.
  // When > 0 and num_threads is automatic (<= 0), the number of CPU extraction
  // threads is reduced so the estimated peak working set fits this budget --
  // useful on memory-constrained machines (e.g. 16 GB laptops) to keep COLMAP
  // from exhausting RAM and starving other applications. For ALIKED on Apple
  // (one extractor whose memory scales with image pixels) it instead caps
  // max_image_size, including explicit and quality-preset sizes. 0 disables
  // the cap (default, full quality), preserving historical behavior on all
  // platforms. Ignored for GPU extraction.
  double max_memory_gb = 0.0;

  // Whether to use the GPU for feature extraction.
#ifdef COLMAP_GPU_ENABLED
  bool use_gpu = true;
#else
  bool use_gpu = false;
#endif

  // Index of the GPU used for feature extraction. For multi-GPU extraction,
  // you should separate multiple GPU indices by comma, e.g., "0,1,2,3".
  std::string gpu_index = "-1";

  // Whether the selected extractor requires RGB (or grayscale) images.
  bool RequiresRGB() const;

  // Whether the selected extractor requires OpenGL.
  bool RequiresOpenGL() const;

  // Returns the effective maximum image size. If max_image_size is set to -1,
  // the appropriate size is selected automatically based on the extractor type.
  int EffMaxImageSize() const;

  bool Check() const;
};

class FeatureExtractor {
 public:
  virtual ~FeatureExtractor() = default;

  static std::unique_ptr<FeatureExtractor> Create(
      const FeatureExtractionOptions& options);

  virtual bool Extract(const Bitmap& bitmap,
                       FeatureKeypoints* keypoints,
                       FeatureDescriptors* descriptors) = 0;
};

}  // namespace colmap
