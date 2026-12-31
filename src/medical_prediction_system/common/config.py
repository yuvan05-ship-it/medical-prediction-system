"""
Configuration loading using OmegaConf with Hydra-style overrides.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
import omegaconf
from omegaconf import DictConfig, OmegaConf, MISSING


@dataclass
class Config:
    """Typed configuration container."""
    project: DictConfig = field(default_factory=dict)
    data: DictConfig = field(default_factory=dict)
    logging: DictConfig = field(default_factory=dict)
    training: DictConfig = field(default_factory=dict)
    optimizer: DictConfig = field(default_factory=dict)
    scheduler: DictConfig = field(default_factory=dict)
    augmentation: DictConfig = field(default_factory=dict)
    evaluation: DictConfig = field(default_factory=dict)
    explainability: DictConfig = field(default_factory=dict)
    api: DictConfig = field(default_factory=dict)
    frontend: DictConfig = field(default_factory=dict)

    # Module-specific (populated dynamically)
    module: DictConfig = field(default_factory=dict)
    model: DictConfig = field(default_factory=dict)
    dataset: DictConfig = field(default_factory=dict)
    split: DictConfig = field(default_factory=dict)
    imbalance: DictConfig = field(default_factory=dict)
    tta: DictConfig = field(default_factory=dict)

    def __getattr__(self, name: str) -> Any:
        """Allow attribute access to nested configs."""
        if name in self.__dataclass_fields__:
            return getattr(self, name)
        raise AttributeError(f"Config has no attribute '{name}'")

    def to_dict(self) -> Dict[str, Any]:
        """Convert to plain dictionary."""
        return OmegaConf.to_container(self, resolve=True)


def load_config(
    config_name: str = "base",
    overrides: Optional[List[str]] = None,
    config_dir: Optional[Union[str, Path]] = None,
) -> Config:
    """
    Load configuration from YAML files with optional overrides.

    Args:
        config_name: Base config file name (without .yaml)
        overrides: List of Hydra-style overrides (e.g., ["training.epochs=100", "model.backbone=resnet50"])
        config_dir: Directory containing config files (defaults to configs/)

    Returns:
        Config object with merged configuration
    """
    if config_dir is None:
        # Resolve the configs directory robustly. When the package is installed
        # non-editable into site-packages (e.g. in a Docker container), __file__
        # points to site-packages, so parents[3] would be wrong. Try several
        # candidate locations and fall back to the source-tree layout for the
        # error message.
        _candidates = [
            Path(__file__).parents[3] / "configs",  # source tree layout
            Path("/app/configs"),                    # Docker/production layout
            Path.cwd() / "configs",                  # CWD layout
        ]
        config_dir = None
        for _c in _candidates:
            if _c.exists():
                config_dir = _c
                break
        if config_dir is None:
            config_dir = _candidates[0]
    else:
        config_dir = Path(config_dir)

    # Load base config
    base_path = config_dir / f"{config_name}.yaml"
    if not base_path.exists():
        raise FileNotFoundError(f"Base config not found: {base_path}")

    base_cfg = OmegaConf.load(base_path)

    # Load module-specific config if it exists
    module_cfg = DictConfig({})
    module_path = config_dir / f"{config_name}.yaml"
    if module_path != base_path and module_path.exists():
        module_cfg = OmegaConf.load(module_path)

    # Merge configs
    cfg = OmegaConf.merge(base_cfg, module_cfg)

    # Apply overrides
    if overrides:
        override_cfg = OmegaConf.from_dotlist(overrides)
        cfg = OmegaConf.merge(cfg, override_cfg)

    # Resolve interpolations
    OmegaConf.resolve(cfg)

    # Convert to typed Config
    return _dictconfig_to_config(cfg)


def load_module_config(
    module_name: str,
    overrides: Optional[List[str]] = None,
    config_dir: Optional[Union[str, Path]] = None,
) -> Config:
    """
    Load configuration for a specific module (chest_xray, retinopathy, kidney, ecg).

    Args:
        module_name: Name of the module
        overrides: Hydra-style overrides
        config_dir: Config directory

    Returns:
        Merged Config object
    """
    if config_dir is None:
        # Resolve the configs directory robustly. When the package is installed
        # non-editable into site-packages (e.g. in a Docker container), __file__
        # points to site-packages, so parents[3] would be wrong. Try several
        # candidate locations and fall back to the source-tree layout for the
        # error message.
        _candidates = [
            Path(__file__).parents[3] / "configs",  # source tree layout
            Path("/app/configs"),                    # Docker/production layout
            Path.cwd() / "configs",                  # CWD layout
        ]
        config_dir = None
        for _c in _candidates:
            if _c.exists():
                config_dir = _c
                break
        if config_dir is None:
            config_dir = _candidates[0]
    else:
        config_dir = Path(config_dir)

    # Load base config first
    base_cfg = OmegaConf.load(config_dir / "base.yaml")

    # Load module config
    module_path = config_dir / f"{module_name}.yaml"
    if not module_path.exists():
        raise FileNotFoundError(f"Module config not found: {module_path}")

    module_cfg = OmegaConf.load(module_path)

    # Merge
    cfg = OmegaConf.merge(base_cfg, module_cfg)

    # Apply overrides
    if overrides:
        override_cfg = OmegaConf.from_dotlist(overrides)
        cfg = OmegaConf.merge(cfg, override_cfg)

    OmegaConf.resolve(cfg)

    return _dictconfig_to_config(cfg)


def _dictconfig_to_config(cfg: DictConfig) -> Config:
    """Convert DictConfig to typed Config dataclass."""
    config = Config()

    # Map known sections
    for section in [
        "project", "data", "logging", "training", "optimizer",
        "scheduler", "augmentation", "evaluation", "explainability",
        "api", "frontend", "module", "model", "dataset",
        "split", "imbalance", "tta"
    ]:
        if section in cfg:
            setattr(config, section, cfg[section])

    return config


def save_config(config: Config, path: Union[str, Path]) -> None:
    """Save configuration to YAML file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(config=config.to_dict(), f=path)


def print_config(config: Config, resolve: bool = True) -> None:
    """Pretty print configuration."""
    container = config.to_dict() if resolve else OmegaConf.to_container(config, resolve=False)
    print(OmegaConf.to_yaml(container))