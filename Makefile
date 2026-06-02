.PHONY: run video all clean help

REFERENCE   ?= reference.jpg
INPUT_DIR   ?= input_images
OUTPUT_DIR  ?= aligned_images

VIDEO_OUTPUT ?= preview.mp4
VIDEO_FORMAT ?= mp4
DURATION     ?= 1.0

# Set WHITE_BALANCE=--white-balance to enable Reinhard LAB color correction (chrominance only).
WHITE_BALANCE ?=
DETECT_SCALE  ?= 0.5
FEATURES      ?= sift
# Set WIDTH to a pixel count (e.g. 800) or percentage (e.g. 50%) to resize output.
WIDTH    ?=
END_HOLD ?= 0.0

run:
	python3 main.py --reference $(REFERENCE) --input $(INPUT_DIR) --output $(OUTPUT_DIR) \
		--detect-scale $(DETECT_SCALE) --features $(FEATURES) $(WHITE_BALANCE)

video:
	python3 video.py --input $(OUTPUT_DIR) --output $(VIDEO_OUTPUT) --format $(VIDEO_FORMAT) \
		--duration $(DURATION) --end-hold $(END_HOLD) $(if $(WIDTH),--width $(WIDTH),)

all: run video

clean:
	rm -rf $(OUTPUT_DIR)/*

help:
	@printf "Usage: make [target] [VARIABLE=value ...]\n"
	@printf "\n"
	@printf "Targets:\n"
	@printf "  all    Align images then render video\n"
	@printf "  run    Align images only\n"
	@printf "  video  Render video only\n"
	@printf "  clean  Remove aligned output directory\n"
	@printf "\n"
	@printf "Alignment variables (run / all):\n"
	@printf "  REFERENCE=<path>           reference frame          (default: reference.jpg)\n"
	@printf "  INPUT_DIR=<dir>            input directory          (default: input_images)\n"
	@printf "  OUTPUT_DIR=<dir>           output directory         (default: aligned_images)\n"
	@printf "  WHITE_BALANCE=--white-balance  enable color correction\n"
	@printf "  DETECT_SCALE=<0..1>        detection downscale      (default: 0.5)\n"
	@printf "  FEATURES=sift|orb          feature detector         (default: sift)\n"
	@printf "\n"
	@printf "Render variables (video / all):\n"
	@printf "  VIDEO_OUTPUT=<path>        output file              (default: preview.mp4)\n"
	@printf "  VIDEO_FORMAT=mp4|gif       format                   (default: mp4)\n"
	@printf "  DURATION=<seconds>         seconds per frame        (default: 1.0)\n"
	@printf "  END_HOLD=<seconds>         hold last frame          (default: 0.0)\n"
	@printf "  WIDTH=<px|%%>              output width e.g. 800 or 50%%\n"
