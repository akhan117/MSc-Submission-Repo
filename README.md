### Introduction:

Commercially viable, procedurally generated
virtual urban environments have historically remained a niche
application, with most efforts focusing on natural terrain or
dungeon generation instead. Recent advancements in urban
data acquisition, from high-density LiDAR to comprehensive
documentation of building geometry, have opened the door to
new approaches in Data-Driven Procedural City Generation.
This work investigates the challenges of generating realistic 3D
urban terrain by breaking it down into two components:
Template-Based Urban Zone Layout Generation using a
Generative Adversarial Network and Building Height
Prediction (Mean Absolute Error < 1.34 m), which is achieved
through a hybrid Convolutional Neural Network-Multilayer
Perceptron architecture. Both approaches leverage the publicly
available Building Footprints dataset for the city of San
Francisco.

### Datasets:

The LiDAR data used in this project is from the CA
SanFrancisco 1 B23 (SF B23) (USGS, 2024) dataset,
compiled by the U.S. Geological Survey 3D Elevation
Program. Consisting of 13,088,433,078 points over a survey
area of 211 km2
, this dataset was published on 22nd August
2024 and provides a comprehensive three-dimensional
recreation of the city of San Francisco. This dataset consists
of 652 zones, divided by latitude and longitude.
The City and County of San Francisco provided the
Building Footprints data (DataSF, 2018) used. The dataset
consists of a total of 177,023 footprints, each with 45 columns,
and is consistently being updated. At the time of writing, the
last update to this dataset was on 29th July 2025, with its
original release being on October 16th, 2018. Due to this, there
are slight mismatches between this data and the LiDAR data,
usually due to buildings being erected or renovated in the last
year. During this study, extreme outliers based on the height
model input features were excluded, leading to a final count
of 158,122 entries.

The columns hgt_median_m, indicating the median height
of the building roof in meters, and shape, a MultiPolygon
Datatype used to reconstruct the shape and location of the
building, were of particular importance in this study. The
shape data was initially provided in the EPSG:4326 CRS,
which meant the values provided were latitudinal and
longitudinal. To convert these values into workable numerical
inputs for the models, they needed to be converted into a
meter-based CRS. EPSG:32610 was chosen as a suitable CRS
for the location of San Francisco.

### Pipeline:

For building placement, a GAN-based approach was
considered. A GAN was considered ahead of a diffusion
model because it enables efficient placement of pre-existing
discrete building masks with perfectly sharp, binary edges.
Unlike diffusion pipelines, which iteratively denoise
Gaussian-corrupted inputs and tend to blur high-contrast
boundaries, a GAN can be designed to learn to copy and warp
real clusters directly from our dataset without ever
hallucinating new shapes or softening mask outlines.
As is typical fashion for any GAN, the generator (G) was
tasked with creating realistic zone outputs. At the same time,
the discriminator (D) worked to accurately determine whether
these zones were from G or the original dataset.
To reduce the dimensionality of the problem, clusters of
buildings were considered, rather than individual buildings.
These clusters, or “templates”, each consisted of up to 100
buildings, with a maximum radius of 150 meters, and were
constructed such that any given building could only be part of
a single cluster. Clusters that did not meet the requirements of
containing at least 50 buildings or a pixel coverage of 3% were
discarded.

The generator portion of the GAN was then trained to
place these clusters convincingly. This model, referred to here as
TemplateGen is designed to place K cluster templates onto a 512x512 canvas
in a way that avoids overlap and respects plausibility.
TemplateGen first samples K building masks from the
predefined template bank consisting of 1,583 templates.
Before each placement, a lightweight CNN processes the
current occupancy map and encodes it into a context vector.
This context vector is then concatenated with a latent code z,
and passed through a two-layer pose prediction MLP that
produces a translation and rotation for the template.
The predicted transformation is applied to the template
using affine warping. This placement is acceptable only if the
template has no overlap with the current occupancy guard,
which consists of the prior placements with a 7-pixel dilation.
If it is not, the model will resample the transformation up to
25 times. The final layout is built sequentially by placing as
many templates as are suitable.

TemplateGen is built to return metadata about how and
where each cluster and building is placed, enabling
compatibility with the height model.

ZoneDisc, the discriminator used in this pipeline, follows
the PatchGAN-style architecture (Isola et al., 2016) adapted to
the task of evaluating the outputs of TemplateGen. Rather
than producing a single accurate/false label for an entire zone,
it outputs a feature map where each spatial location
corresponds to a decision about a local patch. This structure
was used to provide finer-grained feedback to the generator,
helping the creation of realistic local patterns, rather than just
realism on a global scale.

The training strategy followed an adversarial setup
inspired by the Wasserstein GAN (Arjovsky et al., 2017),
incorporating a Gradient Penalty as proposed in WGAN-GP
(Gulrajani et al., 2017) - a widely adopted technique for
improving the stability of GAN training. Two components
here differ from the standard GANs – the WGAN and the GP.
While traditional GANs use a discriminator that outputs a
binary classification: real or fake, WGAN replaces this with a
critic that assigns a score to each sample, indicating how "real"
it appears. The generator is then trained to produce samples
that increase this score, effectively minimising the
Wasserstein distance between the real and generated data
distributions, providing more guidance than a simple binary
decision.

While WGANs improved training quality by using these
scores, the discriminator is required to satisfy a 1-Lipshitz
function – i.e., its gradients must be bounded. The original
work by Arjovsky enforced this by utilising weight clipping,
leading to optimisation issues and capacity loss.
WGAN-GP replaces the weight clipping used in the
original WGAN with a gradient penalty to enforce the
Lipschitz constraint more effectively. Instead of restricting the
model's weights, it adds a penalty term to the critic’s loss when
the magnitude of the gradient concerning its input deviates
from 1. This encourages the critic to behave smoothly and
predictably, leading to more stable training and higher-quality
results, while maintaining its 1-Lipshitz property.
Following the Zone Generation pipeline is the Height
Prediction pipeline. In working with LiDAR data, it became
clear that binary masks alone lack sufficient contextual
information and that predicting continuous heightmaps is too
complex for a lightweight model to handle effectively. As
such, the decision was made to switch to discrete height
prediction, as demonstrated by Biljecki et al. (2017).
This addresses both issues – by discretely predicting the
height of each building, the dimensionality of the problem is
reduced, while also allowing building-specific features to be
used. There are two forms of building features used in the final
height model – scalar features and image features. By utilising
the EPSG:32610 shape data, perimeter and area can be
calculated in meters, matching the height data. Additionally,
shape data can be used to obtain the number of vertices and
the number of other buildings within 30 meters, allowing them
to be used as features.

The number of neighbouring buildings was used as a
feature, as it can serve as an indicator of the district. For
instance, a high number of neighbours may suggest a more
compact neighbourhood—such as a downtown area—where
taller buildings are typically found.
This method differs from Biljecki's work, as they used a
Random Forest-based approach and had additional
information regarding the purpose and age of their buildings,
which is absent from the Building Footprints dataset. To
compensate for this, we use a CNN with two extra image
features.

These two image-based features are illustrated in Figure 8:
a binary mask of the entire zone and a binary mask of the
target building. The zone mask provides broader contextual
information about the surrounding neighbourhood, while the
building mask captures the specific shape and position of the
building within that context.
Normalised longitude and latitude were not part of the
feature set, the rationale being to prevent newly generated
zones from copying the height map distribution of San
Francisco, despite having a completely different building
structure.

The opportunity to use these zone and building masks
motivated the use of a CNN-based approach rather than the
Random Forest used in the original paper. The addition of
scalar features also influences the decision to create a hybrid
CNN-MLP architecture for height prediction, referred to as
BuildingHeightCNN.
Since the priority for this height model was to predict
building heights for new zones rather than re-generating
height for a known city, a more standard 80:20 training and
validation split was used to measure performance, rather than
the 10:90 split used by Biljecki et al. 


