
[This project](https://github.com/mbastola/neural-nets-in-python/tree/master/convolutional-neural-nets/neural_style_transfer) is about my experiments with Van Gogh’s paintings and the Neural Style Transer (NST) algorithm. Van Gogh is one of my favorite post-impressionist and impressionism is my favorite art genre. Turns out, these early style transfer algorithms work best with impressionism/post-impression. Then, last weekend I watched [Loving Vincent](https://youtu.be/CGzKnyhYDQI), and that provided me not just the inspiration I needed but also a test bench.

Loving Vincent is a beautiful movie. It reconstructs the lonely artist’s mental breakdown from the perspectives of people close to him. Aside from reconstruction in a sense of narrative, the movie was also reconstruction in material, which was surprising. The entire movie comprises of animations of reimagined Van Gogh’s paintings. It recreated 94 Van Gogh’s originals while creating about 67K oil paintings around them as animation keyframes. Needless to say it is a huge collaboration of thousands of artists and dedicated hours. In my experiment, I will use NST to recreate some keyframes of the film. We will compare the results with the movie recreations of Van Gogh paintings.

The [paper](https://www.cv-foundation.org/openaccess/content_cvpr_2016/papers/Gatys_Image_Style_Transfer_CVPR_2016_paper.pdf) defines NST as a simple a+b =c algorithm. We use a pre-trained CNN architecture, VGG-19, and combine losses from Content Image (a) and a Style Image (b) that adds up to the final result (c). In our experiments, original Van Gogh's will be the Style image, the Content Image will be the images that the artists of Loving VIncent used as their inspiration (See below with style image, content image, nst output, and loving vincent render from L2R ). I was able to find them in the behind-the-scenes footage of the movie [here](https://www.youtube.com/watch?v=eOtwJL4iV8s). The final output of this algorithm will be judged from the final render clips of the movie. Well, it is said that a pen is mightier than a sword. At times, a brush is mightier than a pen. So lets now bring gpu's to the brush fight..

![png](imgs/example1.png)

## Theory:

### a. Content Loss

Let the input image be denoted by vector p. After a feed forward step, an output image x is generated. The pre-trained VGG-19 filters p with encoding on each layer into feature representations Fl that will eventually result in x. Let Pl denote the encoding on the input image p in feature space for that particular convolution layer l. The content loss is the loss measure that minimizes the squared distance between and Pl and Fl. Or,

![alt text](imgs/eq1.png)

where i is the filter index in the node j in layer l. Below is the chunk of the Keras code specific to the content loss. However, instead of sum I used the mean which gave the best results. The code uses the ‘block5_conv2’ or the layer 15 in VGG-19 instead of ‘block4_conv2’ as the paper recommended.

```python
    model = vgg19.VGG19(input_tensor=input_tensor,
                        weights='imagenet', include_top=False)
                        
    # get the symbolic outputs of each "key" layer (we gave them unique names).
    outputs_dict = dict([(layer.name, layer.output) for layer in model.layers])

    def content_loss(base, combination):
        #return K.sum(K.square(combination - base))
        return 0.5*K.mean(K.square(combination - base))

    # combine these loss functions into a single scalar
    loss = K.variable(0.0)
    layer_features = outputs_dict['block5_conv2']
    base_image_features = layer_features[0, :, :, :]
    combination_features = layer_features[2, :, :, :]
    loss += content_weight * content_loss(base_image_features, combination_features)
```
Below are some content-only loss node outputs. First 10 are the outputs for 10 iterations of block5_conv2, next three the 10th iterations for block4_conv2, block3_conv3 and block2_conv2, the final image is the content image used. Note that early convolutions are easily reconstructed by the network.

![alt text](imgs/loss1.png)

### b. Style Loss

The style loss is generated with the Gram matrix, which is the inner product between representations Fil and Fjl for each convolution feature i and j in layer l. Or,

![alt text](imgs/eq2.png)

Let wl be weight of each style layer. Then the contribution to the style loss by each layer is given by El which is the L2 norm of Pl wrt the gram Gl. Nl is the sum of all i i.e. total feature maps for the layer l and Ml is the total pixel size in a feature map. The total loss is the sum of all El given by:

![alt text](imgs/eq3.png)

Below is the code pertaining to the Style loss. The minor modification is to use user defined weights for each layer instead of equal normalized weights for all layers.

```python
    # compute the neural style loss

    # first we need to define 4 util functions
    # the gram matrix of an image tensor (feature-wise outer product)
    def gram_matrix(x):
        assert K.ndim(x) == 3
        if K.image_data_format() == 'channels_first':
            features = K.batch_flatten(x)
        else:
            features = K.batch_flatten(K.permute_dimensions(x, (2, 0, 1)))
        gram = K.dot(features, K.transpose(features))
        return gram

    # the "style loss" is designed to maintain
    # the style of the reference image in the generated image.
    # It is based on the gram matrices (which capture style) of
    # feature maps from the style reference image
    # and from the generated image

    def style_loss(style, combination):
        assert K.ndim(style) == 3
        assert K.ndim(combination) == 3
        S = gram_matrix(style)
        C = gram_matrix(combination)
        channels = 3
        size = img_nrows * img_ncols
        #return K.sum(K.square(S - C)) / (4.0 * (channels ** 2) * (size ** 2))
        return 0.25*K.mean(K.square(S - C)) / (4.0 * (channels ** 2) * (size ** 2))
        
    feature_layers = ['block1_conv1', 'block2_conv1',
                    'block3_conv1', 'block4_conv1',
                    'block5_conv1']
    style_layer_weights = [0.2, 0.4, 0.5, 0.1, 0.6];
    #style_layer_weights = [0.2, 0.2, 0.3, 0.5, 0.6]; //playing with diff params
    #style_layer_weights = [0.2, 0.2, 0.2, 0.2, 0.2 ];

    i_ = 0
    for layer_name in feature_layers:
        layer_features = outputs_dict[layer_name]
        style_reference_features = layer_features[1, :, :, :]
        combination_features = layer_features[2, :, :, :]
        #sl = style_loss(style_reference_features, combination_features)
        #loss += (style_weight / len(feature_layers)) * sl
        sl = style_layer_weights[i_]*style_loss(style_referen_features, combination_features)
        loss += style_weight * sl
        i_+=1
```
Below are some style-only loss node outputs. First 10 are the outputs for 10 iterations of block2_conv1, next three the 10th iterations for block3_conv1, block4_conv1 and block5_conv1, the final image is the style image used. Note that early convolutions show more localized feature representations.

![alt text](imgs/loss2.png)

### c. Total Loss

In addition to the content loss, a total variation loss is added that works as a regularizer. Hence the total loss:

![alt text](imgs/eq4.png)

which is a+b = c as discussed. Below is the code for total loss in Keras:

```python
    def total_variation_loss(x):
        assert K.ndim(x) == 4
        if K.image_data_format() == 'channels_first':
            a = K.square(
                x[:, :, :img_nrows - 1, :img_ncols - 1] - x[:, :, 1:, :img_ncols - 1])
            b = K.square(
                x[:, :, :img_nrows - 1, :img_ncols - 1] - x[:, :, :img_nrows - 1, 1:])
        else:
            a = K.square(
                x[:, :img_nrows - 1, :img_ncols - 1, :] - x[:, 1:, :img_ncols - 1, :])
            b = K.square(
                x[:, :img_nrows - 1, :img_ncols - 1, :] - x[:, :img_nrows - 1, 1:, :])
        #return K.sum(K.pow(a + b, 1.25))
        return K.mean(K.pow(a + b, 1.25))

    loss += total_variation_weight * total_variation_loss(combination_image)
```

## Experiments


### a. Fine Tuning

The fist four images were resulted from some non-Keras implementations of the NST and different optimization attempts. The fourth used original Keras version with sums instead of mean for all the loss functions and when style_weight/content_weight ~ 10000 as recommended in the paper. The fifth and sixth images resulted from using means instead of sums in computing style and content loss functions respectively. The parameters for eighth image was fine tuned to: –content weight 1.0 –style weight 10 –tv_weight 0.1 with style_layer_weights = [0.2, 0.4, 0.5, 0.1, 0.6] with sums substituted to means in all the loss functions. Almost all other images worked well in this range. All the results are the 10th iterations of the [L-BFGS-B](https://en.wikipedia.org/wiki/Limited-memory_BFGS) function minimizer.

![alt text](imgs/expt1.png)

### b. Color Consistency

The strength of the NST algorithm, at least with the best fine tuned implementation I can corroborate, decreased significantly as the style image departed from the content image, or when the pixel histogram distances were high. For quick fix, I added some similar images to the background and maintained ambient color consistencies. Observe results in each pair below ( left being the content image and the right the NST solution).

![alt text](imgs/expt2.png)

### c. Size Variations

The Keras version of the algorithm is written such that the style image is resized to the content image. So, to get more granular brush strokes, I used a quick hack of making sizes of content image smaller (there must be a better way). For all the triads of images below, the second is the result of the reduced content image size while the third is the result of customized overlays between the first and the second, where the second is resized to the first.

![alt text](imgs/expt3.png)

## Results

### Portraits
![png](imgs/portraits.png)
<center>Style image, content image, nst output, and loving vincent (ground truth) render from L2R</center> 

### Landscapes

![png](imgs/landscapes.png)
<center>Style image, content image, nst output render from L2R</center>

## Summary 

The neural paintings look structurally and aesthetically `good` after the optimizations, and pretty post impressionist as Van Gogh’s originals. The brush strokes, however, and maybe I need to fine tune the architecture better, I want to leave it up to the reader's judgment. 

![gif](imgs/vid.gif)

We did note an issue of multiple painting subjects in the Experiment section, that the strength of the algorithm decreased significantly as the style image departed from the content image. It makes sense, as the algorithm is only learning the style of individual painting and not that of an artist, which would be learned from a collection of the artist’s work.

## References

#### 1. Bethge, Matthias; Ecker, Alexander S.; Gatys, Leon A. (2016). “Image Style Transfer Using Convolutional Neural Networks”. Cv-foundation.org. pp. 2414–2423. Retrieved 13 February 2019.
#### 2. Keras Examples Directory, Neural Style Transfer (2018), GitHub repository, https://github.com/keras-team/keras/blob/master/examples/neural_style_transfer.py
#### 3. Loving Vincent et al., http://lovingvincent.com