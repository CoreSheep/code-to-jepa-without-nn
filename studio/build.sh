#!/bin/zsh
set -eu
cd "${0:A:h}"
xcrun clang++ -O3 -std=c++20 -fobjc-arc -framework QuartzCore -framework Metal -framework AVFoundation -framework CoreVideo -framework AppKit -framework CoreMedia -framework Foundation metal.mm -o lab-render.$$.tmp
mv lab-render.$$.tmp lab-render
