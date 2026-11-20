from dataclasses import dataclass, Field


@dataclass
class Args:
    dataset_id: str = "SamLegion888/AJILE12-ECOG-POS"

    # PositionalEncoder
    electrode_pos_num_frequencies: int = 32
    electrode_pos_embedding_dim: int = 256
    # SpatialEncoder
    spatial_encoder_num_virtual_channels: int = 128
    spatial_encoder_embedding_dim: int = 256
    spatial_encoder_num_frequencies: int = 32
    
