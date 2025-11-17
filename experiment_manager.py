"""
Experiment management system for NNFE training.

This module provides tools for:
1. Generating unique experiment IDs based on configuration
2. Preventing duplicate experiments  
3. Intelligent experiment naming based on key parameters
4. Tracking experiment history and metadata
5. Comparing and querying past experiments
"""

import hashlib
import json
import sqlite3
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import asdict
import uuid

from config import NNFEConfig


class ExperimentManager:
    """Manages experiments, prevents duplicates, and provides intelligent naming."""
    
    def __init__(self, db_path: str = "experiments.db"):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_database()
    
    def _init_database(self):
        """Initialize experiment tracking database."""
        conn = sqlite3.connect(self.db_path)
        conn.execute('''
            CREATE TABLE IF NOT EXISTS experiments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                config_hash TEXT UNIQUE NOT NULL,
                experiment_name TEXT NOT NULL,
                config_json TEXT NOT NULL,
                status TEXT DEFAULT 'running',
                start_time REAL NOT NULL,
                end_time REAL,
                final_loss REAL,
                total_epochs INTEGER,
                output_dir TEXT NOT NULL,
                notes TEXT,
                created_at REAL NOT NULL
            )
        ''')
        
        conn.execute('''
            CREATE INDEX IF NOT EXISTS idx_config_hash ON experiments(config_hash)
        ''')
        
        conn.execute('''
            CREATE INDEX IF NOT EXISTS idx_experiment_name ON experiments(experiment_name)
        ''')
        
        conn.commit()
        conn.close()
    
    # Fixme: use all fields that affect training results
    # Ignore fields like output paths, logging frequency, etc.
    def generate_config_hash(self, config: NNFEConfig) -> str:
        """Generate unique hash for a configuration.
        
        This hash only considers parameters that affect training results,
        ignoring output paths, logging frequency, etc.
        """
        # Extract only training-relevant parameters
        relevant_config = {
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
            "loss_weights": asdict(config.loss_weights),
            "barrier": asdict(config.barrier),
            "data": {
                "mesh_path": config.data.mesh_path,
                "pressure_range": config.data.pressure_range,
                "num_pressure_points": config.data.num_pressure_points,
                "anchor_dirs": config.data.anchor_dirs,
                "anchor_pressures": config.data.anchor_pressures,
            }
        }
        
        # Create deterministic hash
        config_str = json.dumps(relevant_config, sort_keys=True)
        return hashlib.sha256(config_str.encode()).hexdigest()[:16]
    
    def generate_experiment_name(self, config: NNFEConfig, user_name: Optional[str] = None) -> str:
        """Generate intelligent experiment name based on key parameters."""
        if user_name:
            return user_name
        
        # Extract key distinguishing features
        parts = []
        
        # Model architecture
        parts.append(f"h{config.model.hidden_dim}d{config.model.depth}")
        
        # Key training parameters (if not default)
        if config.training.learning_rate != 1e-3:
            parts.append(f"lr{config.training.learning_rate:.0e}")
        
        if config.training.batch_size != 8:
            parts.append(f"bs{config.training.batch_size}")
        
        if config.training.optimizer != "adamw":
            parts.append(f"{config.training.optimizer}")
        
        # Model features
        if config.model.dropout_rate > 0:
            parts.append(f"drop{config.model.dropout_rate:.1f}")
        
        if config.model.use_ln:
            parts.append("ln")
        
        # Loss weight modifications (if not default)
        if config.loss_weights.w_barrier_final != 1e-3:
            parts.append(f"barrier{config.loss_weights.w_barrier_final:.0e}")
        
        # Pressure range (if not default)
        if config.data.pressure_range != [1e-4, 10.0]:
            p_min, p_max = config.data.pressure_range
            parts.append(f"p{p_min:.0e}_{p_max:.0e}")
        
        # Add timestamp for uniqueness
        timestamp = datetime.now().strftime("%m%d_%H%M")
        
        # Combine parts
        if parts:
            name = "_".join(parts) + f"_{timestamp}"
        else:
            name = f"default_{timestamp}"
        
        return name
    
    def check_existing_experiment(self, config_hash: str) -> Optional[Dict[str, Any]]:
        """Check if experiment with this configuration has been run before."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.execute('''
            SELECT experiment_name, status, start_time, final_loss, output_dir, notes
            FROM experiments 
            WHERE config_hash = ? 
            ORDER BY start_time DESC 
            LIMIT 1
        ''', (config_hash,))
        
        result = cursor.fetchone()
        conn.close()
        
        if result:
            return {
                "experiment_name": result[0],
                "status": result[1],
                "start_time": result[2],
                "final_loss": result[3],
                "output_dir": result[4],
                "notes": result[5]
            }
        return None
    
    def register_experiment(
        self, 
        config: NNFEConfig, 
        experiment_name: str,
        output_dir: str,
        notes: Optional[str] = None
    ) -> str:
        """Register a new experiment and return its hash."""
        config_hash = self.generate_config_hash(config)
        config_json = json.dumps(asdict(config), indent=2)
        
        conn = sqlite3.connect(self.db_path)
        try:
            conn.execute('''
                INSERT INTO experiments 
                (config_hash, experiment_name, config_json, start_time, output_dir, notes, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            ''', (
                config_hash,
                experiment_name, 
                config_json,
                time.time(),
                output_dir,
                notes,
                time.time()
            ))
            conn.commit()
        except sqlite3.IntegrityError:
            # Configuration hash already exists, this is a duplicate
            pass
        finally:
            conn.close()
        
        return config_hash
    
    def update_experiment_status(
        self, 
        config_hash: str, 
        status: str, 
        final_loss: Optional[float] = None,
        total_epochs: Optional[int] = None
    ):
        """Update experiment status and results."""
        conn = sqlite3.connect(self.db_path)
        
        if status == "completed":
            conn.execute('''
                UPDATE experiments 
                SET status = ?, end_time = ?, final_loss = ?, total_epochs = ?
                WHERE config_hash = ?
            ''', (status, time.time(), final_loss, total_epochs, config_hash))
        else:
            conn.execute('''
                UPDATE experiments 
                SET status = ?
                WHERE config_hash = ?
            ''', (status, config_hash))
        
        conn.commit()
        conn.close()
    
    def list_experiments(
        self, 
        limit: int = 20,
        status_filter: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """List recent experiments with their details."""
        conn = sqlite3.connect(self.db_path)
        
        query = '''
            SELECT experiment_name, status, start_time, end_time, final_loss, 
                   total_epochs, output_dir, config_hash, notes
            FROM experiments 
        '''
        params = []
        
        if status_filter:
            query += " WHERE status = ?"
            params.append(status_filter)
        
        query += " ORDER BY start_time DESC LIMIT ?"
        params.append(limit)
        
        cursor = conn.execute(query, params)
        results = cursor.fetchall()
        conn.close()
        
        experiments = []
        for row in results:
            experiments.append({
                "experiment_name": row[0],
                "status": row[1],
                "start_time": datetime.fromtimestamp(row[2]).strftime("%Y-%m-%d %H:%M:%S"),
                "end_time": datetime.fromtimestamp(row[3]).strftime("%Y-%m-%d %H:%M:%S") if row[3] else None,
                "final_loss": row[4],
                "total_epochs": row[5],
                "output_dir": row[6],
                "config_hash": row[7],
                "notes": row[8]
            })
        
        return experiments
    
    def get_experiment_config(self, config_hash: str) -> Optional[Dict[str, Any]]:
        """Get full configuration for an experiment.
        
        Supports both full and partial hash matching.
        """
        conn = sqlite3.connect(self.db_path)
        
        # Try exact match first
        cursor = conn.execute('''
            SELECT config_json FROM experiments WHERE config_hash = ?
        ''', (config_hash,))
        result = cursor.fetchone()
        
        # If no exact match, try partial match
        if not result:
            cursor = conn.execute('''
                SELECT config_json FROM experiments WHERE config_hash LIKE ?
            ''', (f"{config_hash}%",))
            result = cursor.fetchone()
        
        conn.close()
        
        if result:
            return json.loads(result[0])
        return None
    
    def find_similar_experiments(
        self, 
        config: NNFEConfig, 
        tolerance: Dict[str, float] = None
    ) -> List[Dict[str, Any]]:
        """Find experiments with similar configurations."""
        if tolerance is None:
            tolerance = {
                "learning_rate": 0.5,  # 50% tolerance
                "hidden_dim": 0.2,     # 20% tolerance
                "batch_size": 0.3      # 30% tolerance
            }
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.execute('SELECT experiment_name, config_json, final_loss, config_hash FROM experiments')
        
        similar = []
        target_lr = config.training.learning_rate
        target_hidden = config.model.hidden_dim
        target_batch = config.training.batch_size
        
        for row in cursor.fetchall():
            exp_config = json.loads(row[1])
            exp_lr = exp_config['training']['learning_rate']
            exp_hidden = exp_config['model']['hidden_dim'] 
            exp_batch = exp_config['training']['batch_size']
            
            # Check similarity within tolerance
            lr_diff = abs(exp_lr - target_lr) / target_lr
            hidden_diff = abs(exp_hidden - target_hidden) / target_hidden
            batch_diff = abs(exp_batch - target_batch) / target_batch
            
            if (lr_diff <= tolerance.get("learning_rate", 0.5) and
                hidden_diff <= tolerance.get("hidden_dim", 0.2) and
                batch_diff <= tolerance.get("batch_size", 0.3)):
                
                similar.append({
                    "experiment_name": row[0],
                    "final_loss": row[2],
                    "config_hash": row[3],
                    "lr_diff": lr_diff,
                    "hidden_diff": hidden_diff,
                    "batch_diff": batch_diff
                })
        
        conn.close()
        
        # Sort by overall similarity (sum of relative differences)
        similar.sort(key=lambda x: x["lr_diff"] + x["hidden_diff"] + x["batch_diff"])
        return similar
    
    def export_experiment_summary(self, output_file: str = "experiment_summary.json"):
        """Export all experiments to JSON for analysis."""
        experiments = self.list_experiments(limit=1000)  # Get all experiments
        
        summary = {
            "export_time": datetime.now().isoformat(),
            "total_experiments": len(experiments),
            "experiments": experiments
        }
        
        with open(output_file, 'w') as f:
            json.dump(summary, f, indent=2)
        
        return output_file


def create_experiment_config_summary(config: NNFEConfig) -> Dict[str, Any]:
    """Create a human-readable summary of key configuration parameters."""
    return {
        "model_architecture": f"{config.model.hidden_dim}×{config.model.depth} MLP",
        "training_setup": {
            "epochs": config.training.num_epochs,
            "batch_size": config.training.batch_size,
            "learning_rate": config.training.learning_rate,
            "optimizer": config.training.optimizer,
            "weight_decay": config.training.weight_decay,
        },
        "model_features": {
            "dropout_rate": config.model.dropout_rate,
            "layer_norm": config.model.use_ln,
        },
        "loss_weights": {
            "residual": f"{config.loss_weights.w_res_initial} → {config.loss_weights.w_res_final}",
            "barrier": f"{config.loss_weights.w_barrier_initial} → {config.loss_weights.w_barrier_final}",
            "anchor_U": f"{config.loss_weights.w_U_initial} → {config.loss_weights.w_U_final}",
            "anchor_Lk": f"{config.loss_weights.w_Lk_initial} → {config.loss_weights.w_Lk_final}",
        },
        "data_setup": {
            "mesh_path": config.data.mesh_path,
            "pressure_range": config.data.pressure_range,
            "pressure_points": config.data.num_pressure_points,
            "anchor_data": bool(config.data.anchor_dirs),
        },
        "barrier_config": {
            "eJ_range": [config.barrier.eJ_min, config.barrier.eJ_max],
            "softness": config.barrier.softness,
        }
    }


def print_experiment_comparison(exp1_hash: str, exp2_hash: str, manager: ExperimentManager):
    """Print side-by-side comparison of two experiments."""
    config1 = manager.get_experiment_config(exp1_hash)
    config2 = manager.get_experiment_config(exp2_hash)
    
    if not config1 or not config2:
        print("One or both experiments not found!")
        return
    
    print("=" * 80)
    print("EXPERIMENT COMPARISON")
    print("=" * 80)
    
    def compare_values(key, val1, val2):
        if val1 != val2:
            print(f"  {key:20}: {val1} ←→ {val2} {'✓' if val1 == val2 else '✗'}")
        else:
            print(f"  {key:20}: {val1}")
    
    # Compare key parameters
    print("\n📊 MODEL ARCHITECTURE:")
    compare_values("Hidden Dim", config1['model']['hidden_dim'], config2['model']['hidden_dim'])
    compare_values("Depth", config1['model']['depth'], config2['model']['depth'])
    compare_values("Dropout", config1['model']['dropout_rate'], config2['model']['dropout_rate'])
    
    print("\n🏋️ TRAINING SETUP:")
    compare_values("Learning Rate", config1['training']['learning_rate'], config2['training']['learning_rate'])
    compare_values("Batch Size", config1['training']['batch_size'], config2['training']['batch_size'])
    compare_values("Optimizer", config1['training']['optimizer'], config2['training']['optimizer'])
    compare_values("Epochs", config1['training']['num_epochs'], config2['training']['num_epochs'])
    
    print("\n⚖️ LOSS WEIGHTS:")
    compare_values("Barrier Final", config1['loss_weights']['w_barrier_final'], config2['loss_weights']['w_barrier_final'])
    compare_values("U Final", config1['loss_weights']['w_U_final'], config2['loss_weights']['w_U_final'])
    compare_values("Lk Final", config1['loss_weights']['w_Lk_final'], config2['loss_weights']['w_Lk_final'])


if __name__ == "__main__":
    # Demo usage
    from config import create_default_config
    
    manager = ExperimentManager()
    config = create_default_config()
    
    # Generate experiment name
    exp_name = manager.generate_experiment_name(config)
    print(f"Generated experiment name: {exp_name}")
    
    # Check for duplicates
    config_hash = manager.generate_config_hash(config)
    existing = manager.check_existing_experiment(config_hash)
    if existing:
        print(f"Similar experiment exists: {existing['experiment_name']}")
    else:
        print("No duplicate found, safe to run!")
    
    # List recent experiments
    recent = manager.list_experiments(limit=5)
    print(f"\nRecent experiments: {len(recent)} found")
    for exp in recent:
        print(f"  {exp['experiment_name']} - {exp['status']} - {exp['start_time']}")