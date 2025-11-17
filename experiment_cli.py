#!/usr/bin/env python3
"""
Command-line interface for NNFE experiment management.

This tool provides commands for:
- Listing historical experiments
- Finding similar experiments
- Comparing experiment configurations
- Generating experiment names
- Checking for duplicates
"""

import argparse
import sys
from pathlib import Path
from tabulate import tabulate
import json
import sqlite3
from datetime import datetime

from experiment_manager import ExperimentManager, print_experiment_comparison, create_experiment_config_summary
from config import load_config_from_yaml, create_default_config, load_config_from_dict


def cmd_list_experiments(args):
    """List recent experiments."""
    manager = ExperimentManager(args.db_path)
    experiments = manager.list_experiments(limit=args.limit, status_filter=args.status)
    
    if not experiments:
        print("No experiments found.")
        return
    
    # Format for table display
    table_data = []
    for exp in experiments:
        # Truncate long names for display
        name = exp['experiment_name']
        if len(name) > 30:
            name = name[:27] + "..."
        
        # Format loss
        loss_str = f"{exp['final_loss']:.6f}" if exp['final_loss'] else "N/A"
        
        # Format duration
        if exp['end_time']:
            duration = "completed"
        else:
            duration = exp['status']
        
        table_data.append([
            name,
            exp['status'],
            exp['start_time'],
            loss_str,
            exp.get('total_epochs', 'N/A'),
            exp['config_hash'][:8] + "..."
        ])
    
    headers = ["Experiment", "Status", "Started", "Final Loss", "Epochs", "Hash"]
    print(f"\n📊 Recent Experiments (showing {len(experiments)}):")
    print(tabulate(table_data, headers=headers, tablefmt="grid"))


def cmd_check_duplicate(args):
    """Check if a configuration would be a duplicate."""
    if args.config:
        config = load_config_from_yaml(args.config)
    else:
        config = create_default_config()
    
    manager = ExperimentManager(args.db_path)
    config_hash = manager.generate_config_hash(config)
    
    existing = manager.check_existing_experiment(config_hash)
    
    print(f"🔍 Configuration hash: {config_hash}")
    
    if existing:
        print(f"⚠️  DUPLICATE FOUND!")
        print(f"   Previous experiment: {existing['experiment_name']}")
        print(f"   Status: {existing['status']}")
        print(f"   Started: {existing['start_time']}")
        if existing['final_loss']:
            print(f"   Final loss: {existing['final_loss']:.6f}")
        print(f"   Output: {existing['output_dir']}")
        
        if args.force:
            print(f"🔄 --force specified, would proceed anyway")
        else:
            print(f"💡 Use --force to run anyway, or check outputs in {existing['output_dir']}")
    else:
        print("✅ No duplicate found, safe to run!")


def cmd_generate_name(args):
    """Generate intelligent experiment name."""
    if args.config:
        config = load_config_from_yaml(args.config)
    else:
        config = create_default_config()
    
    manager = ExperimentManager(args.db_path)
    name = manager.generate_experiment_name(config, args.user_name)
    
    print(f"🏷️  Generated experiment name: {name}")
    
    if args.show_summary:
        from experiment_manager import create_experiment_config_summary
        summary = create_experiment_config_summary(config)
        print(f"\n📋 Configuration Summary:")
        print(json.dumps(summary, indent=2))


def cmd_find_similar(args):
    """Find experiments with similar configurations."""
    if args.config:
        config = load_config_from_yaml(args.config)
    else:
        config = create_default_config()
    
    manager = ExperimentManager(args.db_path)
    similar = manager.find_similar_experiments(config)
    
    if not similar:
        print("🔍 No similar experiments found.")
        return
    
    print(f"🔍 Found {len(similar)} similar experiments:")
    
    table_data = []
    for exp in similar[:args.limit]:
        table_data.append([
            exp['experiment_name'][:30] + ("..." if len(exp['experiment_name']) > 30 else ""),
            f"{exp['final_loss']:.6f}" if exp['final_loss'] else "N/A",
            f"{exp['lr_diff']:.1%}",
            f"{exp['hidden_diff']:.1%}",
            f"{exp['batch_diff']:.1%}",
            exp['config_hash'][:8] + "..."
        ])
    
    headers = ["Experiment", "Final Loss", "LR Diff", "Hidden Diff", "Batch Diff", "Hash"]
    print(tabulate(table_data, headers=headers, tablefmt="grid"))


def cmd_compare(args):
    """Compare two experiments."""
    manager = ExperimentManager(args.db_path)
    print_experiment_comparison(args.hash1, args.hash2, manager)


def cmd_show_config(args):
    """Show full configuration for an experiment."""
    manager = ExperimentManager(args.db_path)
    config = manager.get_experiment_config(args.hash)
    
    if not config:
        print(f"❌ Experiment with hash {args.hash} not found.")
        return
    
    print(f"🔧 Configuration for experiment {args.hash}:")
    print(json.dumps(config, indent=2))


def cmd_show_experiment(args):
    """Show detailed information for a single experiment."""
    manager = ExperimentManager(args.db_path)
    
    # Get experiment details
    conn = manager.db.connect() if hasattr(manager, 'db') else sqlite3.connect(manager.db_path)
    cursor = conn.execute('''
        SELECT experiment_name, status, start_time, end_time, final_loss, 
               total_epochs, output_dir, config_hash, notes, config_json
        FROM experiments 
        WHERE config_hash = ? OR config_hash LIKE ?
        ORDER BY start_time DESC 
        LIMIT 1
    ''', (args.hash, f"{args.hash}%"))
    
    result = cursor.fetchone()
    conn.close()
    
    if not result:
        print(f"❌ Experiment with hash {args.hash} not found.")
        return
    
    # Parse result
    exp_name, status, start_time, end_time, final_loss, total_epochs, output_dir, config_hash, notes, config_json = result
    config = json.loads(config_json)
    
    print("=" * 80)
    print("EXPERIMENT DETAILS")
    print("=" * 80)
    
    # Basic info
    print(f"\n📋 Basic Information:")
    print(f"  Name: {exp_name}")
    print(f"  Hash: {config_hash}")
    print(f"  Status: {status}")
    
    # Timing info
    print(f"\n⏰ Timing:")
    start_dt = datetime.fromtimestamp(start_time).strftime("%Y-%m-%d %H:%M:%S")
    print(f"  Started: {start_dt}")
    
    if end_time:
        end_dt = datetime.fromtimestamp(end_time).strftime("%Y-%m-%d %H:%M:%S")
        duration = end_time - start_time
        print(f"  Ended: {end_dt}")
        print(f"  Duration: {duration:.1f} seconds")
    else:
        print(f"  Ended: Still running")
    
    # Results
    print(f"\n📊 Results:")
    if final_loss is not None:
        print(f"  Final Loss: {final_loss:.6f}")
    else:
        print(f"  Final Loss: N/A")
    
    if total_epochs is not None:
        # Handle potential binary data from database (JAX array serialization issue)
        if isinstance(total_epochs, bytes):
            if len(total_epochs) == 4 and total_epochs == b'\x00\x00\x00\x00':
                total_epochs = 0  # Known bug: JAX scalar stored as zeros
            else:
                try:
                    total_epochs = int.from_bytes(total_epochs, byteorder='big')
                except:
                    total_epochs = 0
        print(f"  Total Epochs: {total_epochs}")
    else:
        print(f"  Total Epochs: N/A")
    
    # Configuration summary
    print(f"\n🔧 Configuration Summary:")
    summary = create_experiment_config_summary(load_config_from_dict(config))
    print(f"  Model: {summary['model_architecture']}")
    print(f"  Training: {config['training']['num_epochs']} epochs, lr={config['training']['learning_rate']:.0e}, bs={config['training']['batch_size']}")
    print(f"  Optimizer: {config['training']['optimizer']}")
    print(f"  Data: {config['data']['mesh_path']}")
    print(f"  Pressure range: {config['data']['pressure_range']}")
    
    # Files and outputs
    print(f"\n📁 Files:")
    print(f"  Output directory: {output_dir}")
    
    # Check if output directory exists and show contents
    output_path = Path(output_dir)
    if output_path.exists():
        files = list(output_path.glob("*"))
        if files:
            print(f"  Generated files ({len(files)}):")
            for file in sorted(files)[:10]:  # Show first 10 files
                size = file.stat().st_size if file.is_file() else 0
                size_str = f"{size/1024:.1f}KB" if size < 1024*1024 else f"{size/(1024*1024):.1f}MB"
                print(f"    - {file.name} ({size_str})")
            if len(files) > 10:
                print(f"    ... and {len(files) - 10} more files")
        else:
            print(f"  No output files found")
    else:
        print(f"  Output directory not found")
    
    # Notes
    if notes:
        print(f"\n📝 Notes:")
        print(f"  {notes}")
    
    # Show key configuration details if requested
    if args.verbose:
        print(f"\n🔧 Full Configuration:")
        print(json.dumps(config, indent=2))
    else:
        print(f"\n💡 Use --verbose to show full configuration")
    
    print("=" * 80)


def cmd_export(args):
    """Export experiment database to JSON."""
    manager = ExperimentManager(args.db_path)
    output_file = manager.export_experiment_summary(args.output)
    
    print(f"📤 Exported experiment database to: {output_file}")
    
    # Show summary stats
    with open(output_file, 'r') as f:
        data = json.load(f)
    
    total = data['total_experiments']
    completed = sum(1 for exp in data['experiments'] if exp['status'] == 'completed')
    running = sum(1 for exp in data['experiments'] if exp['status'] == 'running')
    failed = sum(1 for exp in data['experiments'] if exp['status'] == 'failed')
    
    print(f"📊 Summary: {total} total experiments")
    print(f"   ✅ {completed} completed")
    print(f"   🏃 {running} running") 
    print(f"   ❌ {failed} failed")


def cmd_clean(args):
    """Clean up failed/incomplete experiments."""
    manager = ExperimentManager(args.db_path)
    
    # This would implement cleanup logic
    # For now, just show what would be cleaned
    experiments = manager.list_experiments(limit=1000)
    failed = [exp for exp in experiments if exp['status'] in ['failed', 'interrupted']]
    
    if not failed:
        print("🧹 No failed experiments to clean up.")
        return
    
    print(f"🧹 Found {len(failed)} failed experiments that could be cleaned:")
    for exp in failed:
        print(f"   - {exp['experiment_name']} ({exp['status']})")
    
    if args.dry_run:
        print("💡 This was a dry run. Use --confirm to actually clean.")
    elif args.confirm:
        # Implement actual cleanup here
        print("🗑️  Cleanup functionality not yet implemented.")
    else:
        print("💡 Use --confirm to proceed with cleanup.")


def main():
    parser = argparse.ArgumentParser(
        description="NNFE Experiment Management CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # List recent experiments
    python experiment_cli.py list --limit 10

    # Check if config would be duplicate
    python experiment_cli.py check configs/my_config.yaml

    # Generate experiment name
    python experiment_cli.py name configs/my_config.yaml --show-summary

    # Show detailed experiment information
    python experiment_cli.py show abc123

    # Show experiment with full configuration
    python experiment_cli.py show abc123 --verbose

    # Find similar experiments
    python experiment_cli.py similar configs/my_config.yaml

    # Compare two experiments  
    python experiment_cli.py compare abc123 def456

    # Export all experiments
    python experiment_cli.py export experiments.json
        """)
    
    parser.add_argument('--db-path', default='experiments.db', 
                       help='Path to experiment database')
    
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # List command
    list_parser = subparsers.add_parser('list', help='List recent experiments')
    list_parser.add_argument('--limit', type=int, default=20, help='Number of experiments to show')
    list_parser.add_argument('--status', choices=['running', 'completed', 'failed'], 
                           help='Filter by status')
    list_parser.set_defaults(func=cmd_list_experiments)
    
    # Check duplicate command
    check_parser = subparsers.add_parser('check', help='Check for duplicate configuration')
    check_parser.add_argument('config', nargs='?', help='Configuration file (default config if not specified)')
    check_parser.add_argument('--force', action='store_true', help='Indicate would run even if duplicate')
    check_parser.set_defaults(func=cmd_check_duplicate)
    
    # Generate name command
    name_parser = subparsers.add_parser('name', help='Generate experiment name')
    name_parser.add_argument('config', nargs='?', help='Configuration file')
    name_parser.add_argument('--user-name', help='Use custom name instead of generated')
    name_parser.add_argument('--show-summary', action='store_true', help='Show config summary')
    name_parser.set_defaults(func=cmd_generate_name)
    
    # Find similar command
    similar_parser = subparsers.add_parser('similar', help='Find similar experiments')
    similar_parser.add_argument('config', nargs='?', help='Configuration file')
    similar_parser.add_argument('--limit', type=int, default=10, help='Max results to show')
    similar_parser.set_defaults(func=cmd_find_similar)
    
    # Compare command
    compare_parser = subparsers.add_parser('compare', help='Compare two experiments')
    compare_parser.add_argument('hash1', help='First experiment hash')
    compare_parser.add_argument('hash2', help='Second experiment hash')
    compare_parser.set_defaults(func=cmd_compare)
    
    # Show experiment command  
    show_parser = subparsers.add_parser('show', help='Show detailed experiment information')
    show_parser.add_argument('hash', help='Experiment hash (partial or full)')
    show_parser.add_argument('--verbose', '-v', action='store_true', help='Show full configuration')
    show_parser.set_defaults(func=cmd_show_experiment)
    
    # Show config command
    config_parser = subparsers.add_parser('config', help='Show experiment configuration')
    config_parser.add_argument('hash', help='Experiment hash')
    config_parser.set_defaults(func=cmd_show_config)
    
    # Export command
    export_parser = subparsers.add_parser('export', help='Export experiment database')
    export_parser.add_argument('output', default='experiment_summary.json', nargs='?',
                              help='Output file path')
    export_parser.set_defaults(func=cmd_export)
    
    # Clean command
    clean_parser = subparsers.add_parser('clean', help='Clean up failed experiments')
    clean_parser.add_argument('--dry-run', action='store_true', help='Show what would be cleaned')
    clean_parser.add_argument('--confirm', action='store_true', help='Actually perform cleanup')
    clean_parser.set_defaults(func=cmd_clean)
    
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        return
    
    try:
        args.func(args)
    except KeyboardInterrupt:
        print("\n⚠️  Interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"❌ Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()