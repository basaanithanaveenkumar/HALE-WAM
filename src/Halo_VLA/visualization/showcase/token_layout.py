"""Where the blocks of the middle part sit; the wires aim at the same places."""

from __future__ import annotations


class TokenLayout:
    """Page coordinates of the model card: encoders, the decoder and the heads, left to right."""

    X, Y, WIDTH, HEIGHT = 566, 18, 706, 956
    TITLE_HEIGHT = 92

    ENCODER_X, ENCODER_WIDTH = 580, 146
    DECODER_X, DECODER_WIDTH = 752, 318
    DECODER_Y, DECODER_HEIGHT = 146, 816
    DECODER_HEADER = 74
    HEAD_X, HEAD_WIDTH = 1096, 164

    #: vertical centres of the decoder's token rows, in sequence order (first token on top)
    IMAGE_ROW, STATE_ROW, WORD_ROW, FRAME_ROW, ACTION_ROW = 272, 440, 576, 734, 880
    ROW_HEIGHT = 74

    #: heads: top and height
    WORLD_Y, WORLD_HEIGHT = 190, 270
    LANGUAGE_Y, LANGUAGE_HEIGHT = 532, 88
    ACTION_Y, ACTION_HEIGHT = 828, 104

    #: height of the wire that carries the previous frame over the top of the decoder
    PREVIOUS_FRAME_Y = 134

    #: right edge of the left column and left edge of the right column
    LEFT_EDGE, RIGHT_EDGE = 540, 1298
    #: vertical centres of the left and right panels
    PICTURE_Y, STATE_PANEL_Y, INSTRUCTION_Y, REPLY_Y, CHART_Y = 248, 573, 806, 576, 860
