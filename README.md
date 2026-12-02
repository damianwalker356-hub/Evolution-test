# Evolution

<!-- ![alt Evolution](https://img.itch.zone/aW1hZ2UvOTEyMDEvNjA4OTg3LnBuZw==/original/FQbrDj.png) -->

A sandbox game/simulator that demonstrates machine learning with evolutionary algorithms. Inspired by Karl Sims' [Evolving Virtual Creatures](http://www.karlsims.com/papers/siggraph94.pdf).


## Download

* [Play in Browser](https://keiwan.itch.io/evolution)
* [Mac, Windows](https://keiwan.itch.io/evolution/purchase)
* [iOS](https://apps.apple.com/de/app/evolution-simulate-learning-creatures/id1227314223?ign-mpt=uo%3D8)
* [Android](https://play.google.com/store/apps/details?id=com.keiwando.Evolution)


## Support this Project

While you are able to download the source code and build the game for yourself for free, you can also support this project by purchasing copies of it for macOS and Windows on [itch.io](https://keiwan.itch.io/evolution/purchase) or purchasing the iOS version on the App Store. Thank you so much to everybody who has supported this project over the years, whether financially or just by downloading, sharing and leaving reviews. I appreciate it a lot!


## Feedback & More

* [FAQ](http://keiwando.com/evolution/faq)
* [Submit a Bug](https://github.com/keiwando/evolution/issues)
* [GIF Collection](http://keiwando.com/evolution/gifs)
* [Submit a GIF](https://itch.io/t/164239/evolution-gif-collection)
* [Forum](https://keiwan.itch.io/evolution/community)


## Building the Code

In order to build Evolution from its source code you need Unity 6000.2.6f2 with the support module for your target platform. Open the folder in Unity, select a platform (command + shift + B), and build the application. Building for iOS requires macOS and Xcode.

## Learning Modes

The Simulation settings include two learning modes. Evolutionary mode is the default and continues to select, recombine, and mutate creature networks. Reinforcement Learning trains a shared network on-device with episodic policy gradients: each creature's objective fitness is its episode reward, and the network is updated between generations. The simulation objective and population size determine the reward task and number of rollouts.

## Browser Evolution Lab

**[Open the Evolution Lab](https://damianwalker356-hub.github.io/Evolution-test/)** — a standalone browser app that runs without a build step. Visitors can draw a custom skeleton, attach new limbs by placing joints directly on existing bones, save designs in the browser, edit hidden-layer sizes, and choose evolutionary selection, policy-gradient reinforcement learning, or a hybrid that fine-tunes each generation's champion with RL.


## License

Copyright (c) Keiwan Donyagard. All rights reserved.

This project is not technically Open Source. However, you can (and I encourage you to) download, modify and play around with the code for personal and educational purposes, all as long as you don't relicense the code or sell or otherwise redistribute a build of the software (outside of an educational environment).

I wrote about this in more detail [here](http://keiwando.com/evolution/faq/open-source/).

Feel free to [contact me](https://keiwando.com/contact) if you have any questions about this or would like to license the code for a cool project idea of yours.