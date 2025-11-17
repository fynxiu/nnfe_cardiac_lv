"""
Configuration management for NNFE training.

This module defines the complete configuration structure using dataclasses
and provides utilities for loading and validating configurations.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any, Union
from pathlib import Path
import yaml


@dataclass
class ModelConfig:
    """Model architecture configuration."""
    hidden_dim: int = 256
    depth: int = 6
    dropout_rate: float = 0.0
    use_ln: bool = False


@dataclass  
class TrainingConfig:
    """Training process configuration."""
    num_epochs: int = 2000
    batch_size: int = 8
    learning_rate: float = 1e-3
    warmup_epochs: int = 100
    optimizer: str = "adamw"
    weight_decay: float = 1e-4
    gradient_clip_norm: Optional[float] = 1.0
    lr_min: float = 0.0


@dataclass
class LossWeightsConfig:
    """Loss component weights for curriculum learning."""
    # Residual loss (physics)
    w_res_initial: float = 1.0
    w_res_final: float = 1.0
    
    # Barrier loss (prevent element inversion)
    w_barrier_initial: float = 0.0
    w_barrier_final: float = 1e-3
    
    # Anchor losses (supervised learning)
    w_U_initial: float = 0.0
    w_U_final: float = 1.0
    w_Lk_initial: float = 0.0
    w_Lk_final: float = 1.0


@dataclass
class BarrierConfig:
    """Element dilatation barrier configuration."""
    eJ_min: float = 0.5
    eJ_max: float = 2.0
    softness: float = 50.0


@dataclass
class DataConfig:
    """Data loading and processing configuration."""
    mesh_path: str = "data/1x16x10/p2_1x16x10.feb"
    pressure_range: List[float] = field(default_factory=lambda: [1e-4, 10.0])
    num_pressure_points: int = 50
    anchor_dirs: Optional[List[str]] = field(default_factory=lambda: ["data/1x16x10/1e-4", "data/1x16x10/1e-3"])
    anchor_pressures: Optional[List[float]] = field(default_factory=lambda: [1e-4, 1e-3])


@dataclass
class MonitoringConfig:
    """Monitoring and logging configuration."""
    log_every: int = 10
    plot_every: int = 100
    save_every: int = 500
    track_gradients: bool = True
    patience: int = 0  # 0 = no early stopping


@dataclass
class NNFEConfig:
    """Complete NNFE training configuration."""
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    loss_weights: LossWeightsConfig = field(default_factory=LossWeightsConfig)
    barrier: BarrierConfig = field(default_factory=BarrierConfig)
    data: DataConfig = field(default_factory=DataConfig)
    monitoring: MonitoringConfig = field(default_factory=MonitoringConfig)


def load_config_from_dict(config_dict: Dict[str, Any]) -> NNFEConfig:
    """Load configuration from dictionary (loaded from YAML)."""
    
    def safe_get(d: dict, *keys, default=None):
        """Safely get nested dictionary values."""
        for key in keys:
            if isinstance(d, dict) and key in d:
                d = d[key]
            else:
                return default
        return d
    
    # Extract sub-configurations with defaults
    model_dict = config_dict.get("model", {})
    training_dict = config_dict.get("training", {})
    loss_weights_dict = config_dict.get("loss_weights", {})
    barrier_dict = config_dict.get("barrier", {})
    data_dict = config_dict.get("data", {})
    monitoring_dict = config_dict.get("monitoring", {})
    
    # Create sub-config objects
    model_config = ModelConfig(
        hidden_dim=model_dict.get("hidden_dim", 256),
        depth=model_dict.get("depth", 6),
        dropout_rate=model_dict.get("dropout_rate", 0.0),
        use_ln=model_dict.get("use_ln", False),
    )
    
    training_config = TrainingConfig(
        num_epochs=training_dict.get("num_epochs", 2000),
        batch_size=training_dict.get("batch_size", 8),
        learning_rate=training_dict.get("learning_rate", 1e-3),
        warmup_epochs=training_dict.get("warmup_epochs", 100),
        optimizer=training_dict.get("optimizer", "adamw"),
        weight_decay=training_dict.get("weight_decay", 1e-4),
        gradient_clip_norm=training_dict.get("gradient_clip_norm", 1.0),
        lr_min=training_dict.get("lr_min", 0.0),
    )
    
    loss_weights_config = LossWeightsConfig(
        w_res_initial=loss_weights_dict.get("w_res_initial", 1.0),
        w_res_final=loss_weights_dict.get("w_res_final", 1.0),
        w_barrier_initial=loss_weights_dict.get("w_barrier_initial", 0.0),
        w_barrier_final=loss_weights_dict.get("w_barrier_final", 1e-3),
        w_U_initial=loss_weights_dict.get("w_U_initial", 0.0),
        w_U_final=loss_weights_dict.get("w_U_final", 1.0),
        w_Lk_initial=loss_weights_dict.get("w_Lk_initial", 0.0),
        w_Lk_final=loss_weights_dict.get("w_Lk_final", 1.0),
    )
    
    barrier_config = BarrierConfig(
        eJ_min=barrier_dict.get("eJ_min", 0.5),
        eJ_max=barrier_dict.get("eJ_max", 2.0),
        softness=barrier_dict.get("softness", 50.0),
    )
    
    data_config = DataConfig(
        mesh_path=data_dict.get("mesh_path", "data/1x16x10/p2_1x16x10.feb"),
        pressure_range=data_dict.get("pressure_range", [1e-4, 10.0]),
        num_pressure_points=data_dict.get("num_pressure_points", 50),
        anchor_dirs=data_dict.get("anchor_dirs", ["data/1x16x10/1e-4", "data/1x16x10/1e-3"]),
        anchor_pressures=data_dict.get("anchor_pressures", [1e-4, 1e-3]),
    )
    
    monitoring_config = MonitoringConfig(
        log_every=monitoring_dict.get("log_every", 10),
        plot_every=monitoring_dict.get("plot_every", 100),
        save_every=monitoring_dict.get("save_every", 500),
        track_gradients=monitoring_dict.get("track_gradients", True),
        patience=monitoring_dict.get("patience", 0),
    )
    
    return NNFEConfig(
        model=model_config,
        training=training_config,
        loss_weights=loss_weights_config,
        barrier=barrier_config,
        data=data_config,
        monitoring=monitoring_config,
    )


def load_config_from_yaml(yaml_path: Union[str, Path]) -> NNFEConfig:
    """Load configuration from YAML file."""
    yaml_path = Path(yaml_path)
    if not yaml_path.exists():
        raise FileNotFoundError(f"Config file not found: {yaml_path}")
    
    with open(yaml_path, 'r') as f:
        config_dict = yaml.safe_load(f)
    
    return load_config_from_dict(config_dict)


def validate_config(config: NNFEConfig) -> List[str]:
    """Validate configuration and return list of errors."""
    errors = []
    
    # Model validation
    if config.model.hidden_dim <= 0:
        errors.append("model.hidden_dim must be positive")
    if config.model.depth <= 0:
        errors.append("model.depth must be positive")
    if not 0.0 <= config.model.dropout_rate < 1.0:
        errors.append("model.dropout_rate must be in [0.0, 1.0)")
    
    # Training validation
    if config.training.num_epochs <= 0:
        errors.append("training.num_epochs must be positive")
    if config.training.batch_size <= 0:
        errors.append("training.batch_size must be positive")
    if config.training.learning_rate <= 0:
        errors.append("training.learning_rate must be positive")
    if config.training.warmup_epochs < 0:
        errors.append("training.warmup_epochs must be non-negative")
    if config.training.weight_decay < 0:
        errors.append("training.weight_decay must be non-negative")
    if config.training.optimizer not in ["adamw", "adam", "sgd"]:
        errors.append("training.optimizer must be one of: adamw, adam, sgd")
    
    # Barrier validation
    if config.barrier.eJ_min <= 0:
        errors.append("barrier.eJ_min must be positive")
    if config.barrier.eJ_max <= config.barrier.eJ_min:
        errors.append("barrier.eJ_max must be greater than eJ_min")
    if config.barrier.softness <= 0:
        errors.append("barrier.softness must be positive")
    
    # Data validation
    if not Path(config.data.mesh_path).exists():
        errors.append(f"data.mesh_path does not exist: {config.data.mesh_path}")
    if len(config.data.pressure_range) != 2:
        errors.append("data.pressure_range must contain exactly 2 values")
    elif config.data.pressure_range[0] >= config.data.pressure_range[1]:
        errors.append("data.pressure_range[0] must be less than pressure_range[1]")
    if config.data.num_pressure_points <= 0:
        errors.append("data.num_pressure_points must be positive")
    
    # Anchor data validation
    if config.data.anchor_dirs and config.data.anchor_pressures:
        if len(config.data.anchor_dirs) != len(config.data.anchor_pressures):
            errors.append("data.anchor_dirs and anchor_pressures must have same length")
    
    # Monitoring validation
    if config.monitoring.log_every <= 0:
        errors.append("monitoring.log_every must be positive")
    if config.monitoring.plot_every <= 0:
        errors.append("monitoring.plot_every must be positive")
    if config.monitoring.save_every <= 0:
        errors.append("monitoring.save_every must be positive")
    if config.monitoring.patience < 0:
        errors.append("monitoring.patience must be non-negative")
    
    return errors


def create_default_config() -> NNFEConfig:
    """Create default configuration."""
    return NNFEConfig()


def save_config_to_yaml(config: NNFEConfig, yaml_path: Union[str, Path]):
    """Save configuration to YAML file."""
    yaml_path = Path(yaml_path)
    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Convert dataclass to dict
    config_dict = {
        "model": {
            "hidden_dim": config.model.hidden_dim,
            "depth": config.model.depth,
            "dropout_rate": config.model.dropout_rate,
            "use_ln": config.model.use_ln,
        },
        "training": {
            "num_epochs": config.training.num_epochs,
            "batch_size": config.training.batch_size,
            "learning_rate": config.training.learning_rate,
            "warmup_epochs": config.training.warmup_epochs,
            "optimizer": config.training.optimizer,
            "weight_decay": config.training.weight_decay,
            "gradient_clip_norm": config.training.gradient_clip_norm,
        },
        "loss_weights": {
            "w_res_initial": config.loss_weights.w_res_initial,
            "w_res_final": config.loss_weights.w_res_final,
            "w_barrier_initial": config.loss_weights.w_barrier_initial,
            "w_barrier_final": config.loss_weights.w_barrier_final,
            "w_U_initial": config.loss_weights.w_U_initial,
            "w_U_final": config.loss_weights.w_U_final,
            "w_Lk_initial": config.loss_weights.w_Lk_initial,
            "w_Lk_final": config.loss_weights.w_Lk_final,
        },
        "barrier": {
            "eJ_min": config.barrier.eJ_min,
            "eJ_max": config.barrier.eJ_max,
            "softness": config.barrier.softness,
        },
        "data": {
            "mesh_path": config.data.mesh_path,
            "pressure_range": config.data.pressure_range,
            "num_pressure_points": config.data.num_pressure_points,
            "anchor_dirs": config.data.anchor_dirs,
            "anchor_pressures": config.data.anchor_pressures,
        },
        "monitoring": {
            "log_every": config.monitoring.log_every,
            "plot_every": config.monitoring.plot_every,
            "save_every": config.monitoring.save_every,
            "track_gradients": config.monitoring.track_gradients,
            "patience": config.monitoring.patience,
        }
    }
    
    with open(yaml_path, 'w') as f:
        yaml.dump(config_dict, f, default_flow_style=False, indent=2)
