import argparse
import sys
from utils.config import load_config
from utils.logger import AlphaLogger
from datahub import DataHub
from trainhub import TrainHub
from scheduler.task_scheduler import TaskScheduler

def main():
    parser = argparse.ArgumentParser(description='zt-lab Quantitative Research System')
    parser.add_argument('--mode', choices=['rebuild', 'update', 'train', 'full'],
                        default='full', help='Running mode')
    parser.add_argument('--config', default='config/config.yaml', help='Config file path')
    args = parser.parse_args()

    logger = AlphaLogger('main')

    try:
        config = load_config(args.config)

        if 'logging' in config and 'log_path' in config['logging']:
            AlphaLogger.set_config_path(config['logging']['log_path'])

        logger.info("zt-lab Quantitative Research System v1.0.0")
        logger.info(f"Running in {args.mode} mode")
        
        if args.mode in ['rebuild', 'full']:
            datahub = DataHub(config)
            datahub.rebuild_all()
        
        if args.mode in ['update']:
            datahub = DataHub(config)
            datahub.update_incremental()
        
        if args.mode in ['train', 'full']:
            trainhub = TrainHub(config)
            results = trainhub.run_full_pipeline()
            
            if results:
                print("\n=== zt-lab Results ===")
                print(f"Significant factors: {len(results['significant_factors'])}")
                print(f"Top stocks selected: {len(results['top_stocks'])}")
                if results['walkforward_summary']:
                    print(f"Walk-forward mean IC: {results['walkforward_summary']['mean_ic']:.4f}")
        
        logger.info("Execution completed successfully!")
        
    except Exception as e:
        logger.error(f"Error occurred: {e}", exc_info=True)
        sys.exit(1)

if __name__ == '__main__':
    main()