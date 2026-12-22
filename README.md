# nn-garden

It is hard to build intuition for what hidden layers and input features actually do, so this trains a tiny network live in the browser and draws the boundary it learns.

![nn-garden](docs/screenshot.jpg)

## Run it
```
open index.html   # no build step, works from file://
```

Pure JavaScript, tanh hidden layers, plain minibatch gradient descent, so it is fine for small networks and slow for big ones.
Tested with headless Chromium: no console errors, loss falls on circle and xor, controls work, layout fits 380px wide. Not tested on other browsers.
Datasets are generated from a fixed seed, so results are repeatable.

Live: https://sammy1-com.github.io/nn-garden/
