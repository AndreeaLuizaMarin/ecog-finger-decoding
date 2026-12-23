"""The decoders: closed-form models (linear, kalman, contest) and PyTorch networks (the others)."""

from .contest import LiangBougrainDecoder, SwitchingLinearDecoder, finger_states, select_switching
from .conv import TCNDecoder
from .gated import StateGatedDecoder, StateGatedStep, TransientGatedDecoder
from .kalman import DiscriminativeKalmanDecoder, KalmanDecoder, LaggedKalmanDecoder
from .linear import LaggedRidge, lag_matrix, select_ridge
from .manifold import build_manifold_gated
from .possm import POSSMDecoder, POSSMStep
from .recurrent import LSTMDecoder, LSTMStep, ODEDecoder
from .ssm import MambaDecoder, S4DDecoder, S4DLayer, S4DStep, selective_scan
from .training import predict_sequence, train_sequence_model
