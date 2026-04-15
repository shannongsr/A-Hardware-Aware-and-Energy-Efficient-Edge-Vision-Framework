#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import shutil
import argparse
from pathlib import Path
import yaml
from ultralytics import YOLO
import json
import sys
from tabulate import tabulate # 用于打印表格

# -----------------------------------------------------------------------------
# 依赖库 (Dependencies):
# 请确保已安装以下库: pip install ultralytics PyYAML tabulate
# -----------------------------------------------------------------------------

# --- 配置参数 ---
# 原始的包含所有 train/valid/test 路径的 data.yaml
ORIGINAL_DATA_YAML = 'dataset/coffee_robustness_test/data_robustness.yaml'
# 噪声等级列表 (高斯噪声的标准差 sigma)
GAUSSIAN_SIGMAS = [10, 20, 30, 40, 50]
# 评估结果汇总表头
METRICS_HEADERS = ["mAP50-95(B)", "mAP50(B)", "mAP75(B)", "Precision(B)", "Recall(B)"]


# --- 辅助函数 ---
def _resolve(p: Path) -> Path:
    """解析路径并返回绝对路径对象。"""
    return Path(p).expanduser().resolve()

def _write_yaml(obj: dict, p: Path):
    """
    将字典写入 YAML 文件 (用于保存评估结果的 JSON)。
    参数顺序: (内容对象 obj: dict, 路径 p: Path)
    """
    p = _resolve(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        # Note: We use yaml.safe_dump here, but it effectively stores the results dictionary
        json.dump(obj, f, indent=4) # Use json to ensure results dictionary is readable
    
    # 确保 YAML 格式的结果也能被其他工具读取 (尽管 YOLO 默认是 JSON)
    try:
        if p.suffix == '.yaml':
            with open(p.parent / f'{p.stem}_yaml{p.suffix}', "w", encoding="utf-8") as f_yaml:
                yaml.safe_dump(obj, f_yaml, allow_unicode=True, sort_keys=False)
    except Exception:
        pass


# --- 核心评估逻辑 ---
def run_evaluation(
    weights_path: str,
    data_dict: dict,  # <--- 直接接收数据字典
    subset_name: str,
    project_dir: str,
    imgsz: int,
    batch: int,
    conf: float,
    iou: float,
    save_labels: bool,
    out_label_dir: str,
    no_clear_out: bool
) -> dict:
    """
    运行 YOLO 模型在指定子集上的评估。
    """
    weights = _resolve(Path(weights_path))
    project = _resolve(Path(project_dir))
    run_name = f'eval_{subset_name}'
    
    # 打印信息
    print(f"\n[Info] 开始评估子集: {subset_name} (Dataset Path: {data_dict.get('path')})")
    print(f"                                   (Test Dir: {data_dict.get('test')})")

    # 评估
    model = YOLO(str(weights))
    
    # 使用 run_name 作为 name，确保每次运行结果不覆盖
    # 直接将数据字典传递给 data 参数
    results = model.val(
        data=data_dict,
        split="test",
        imgsz=imgsz,
        batch=batch,
        conf=conf,
        iou=iou,
        save_txt=save_labels, # 根据参数启用保存 label
        save_conf=True,
        project=str(project),
        name=run_name,
        verbose=False, # 减少日志输出，方便主控脚本汇总
    )

    # 提取 metrics
    metrics_dict = {}
    try:
        metrics_dict = results.results_dict
    except Exception:
        try:
            m = results.metrics
            metrics_dict = {
                "metrics/mAP50-95(B)": getattr(m, "map", None),
                "metrics/mAP50(B)": getattr(m, "map50", None),
                "metrics/mAP75(B)": getattr(m, "map75", None),
                "metrics/Precision(B)": getattr(m, "mp", None),
                "metrics/Recall(B)": getattr(m, "mr", None),
            }
        except Exception as e:
            print(f"Warning: Could not extract metrics from results. {e}")
            
    # -----------------------------
    # 保存预测 labels 逻辑
    # -----------------------------
    if save_labels and out_label_dir is not None:
        out_label_dir_path = _resolve(Path(out_label_dir))
        pred_label_src = project / run_name / "labels"
        
        target_dir = out_label_dir_path / subset_name # 目标子目录
        target_dir.mkdir(parents=True, exist_ok=True)
        
        if pred_label_src.is_dir():
            if not no_clear_out:
                # 清理目标子目录
                for f in target_dir.iterdir():
                    if f.is_file():
                        f.unlink()
            
            copied = 0
            for f in pred_label_src.iterdir():
                if f.is_file() and f.suffix.lower() == ".txt":
                    shutil.copy2(f, target_dir / f.name)
                    copied += 1
            print(f"-> Copied {copied} label files to: {target_dir}")
        else:
            print(f"-> WARNING: 预测标签文件夹未找到: {pred_label_src}")

    # 将结果写入 JSON 文件，方便后续分析
    results_json_path = project / run_name / "results.json"
    _write_yaml(metrics_dict, results_json_path)

    return metrics_dict


# --- 主控逻辑 (Sweep) ---
def main():
    ap = argparse.ArgumentParser("Run a robustness sweep over all Gaussian noise levels")
    ap.add_argument("--weights", required=True, type=str, help="Path to .pt weights (e.g., 'runs/train/exp/weights/best.pt')")
    ap.add_argument("--data-root-yaml", type=str, default=ORIGINAL_DATA_YAML,
                    help="Path to the master data.yaml (contains all 'test_xx' fields)")
    ap.add_argument("--project", type=str, default="runs/robustness_sweep", help="Ultralytics project dir for all runs")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--iou", type=float, default=0.6)

    # 预测保存参数
    ap.add_argument("--save-labels", action="store_true", help="Enable to save predicted label txt files")
    ap.add_argument("--out-label-dir", type=str, default="runs/predicted_labels",
                    help="Base directory to save predicted labels (will create subfolders per sigma)")

    args = ap.parse_args()

    weights_path = Path(args.weights).expanduser().resolve()
    data_root_yaml_path = Path(args.data_root_yaml).expanduser().resolve()
    
    if not weights_path.exists():
        print(f"错误: 权重文件不存在: {weights_path}")
        sys.exit(1)
    if not data_root_yaml_path.exists():
        print(f"错误: 根数据 YAML 文件不存在: {data_root_yaml_path}")
        print("请运行第一步脚本来创建数据集和此 YAML 文件。")
        sys.exit(1)

    # 1. 加载根 YAML 文件
    try:
        with open(data_root_yaml_path, 'r', encoding='utf-8') as f:
            root_data = yaml.safe_load(f)
    except Exception as e:
        print(f"错误: 无法加载根 YAML 文件 '{data_root_yaml_path}'。{e}")
        sys.exit(1)
        
    # --- 内存中修复配置 ---
    
    # 1.1 修复路径问题：使用绝对路径
    # 获取原始 data_robustness.yaml 所在的目录 (即数据集的根目录: .../dataset/coffee_robustness_test)
    dataset_root_path = data_root_yaml_path.parent.resolve()
    base_path_abs = str(dataset_root_path)

    # 1.2 修复 YOLOv8 键名问题：valid -> val
    # 检查 'valid' 键是否存在，并重命名为 'val'
    if 'valid' in root_data:
        root_data['val'] = root_data.pop('valid')
    # 移除原 YAML 文件中的 'path' 键，避免后续拷贝时覆盖绝对路径
    root_data.pop('path', None) 


    # 2. 循环评估所有噪声等级
    sweep_results = []
    
    print(f"--- 开始鲁棒性评估，共 {len(GAUSSIAN_SIGMAS)} 个噪声等级 ---")
    
    for sigma in GAUSSIAN_SIGMAS:
        subset_key = f'test_{sigma}'
        subset_name = f'test_sigma_{sigma}'
        
        # 获取当前测试集的路径
        test_path = root_data.get(subset_key)
        valid_path = root_data.get('val') # 确保 'val' 键已存在
        
        if not test_path or not valid_path:
            print(f"警告: 根数据中找不到 '{subset_key}' 或 'val' 字段，跳过。")
            continue
            
        # 2.1 构造评估用的字典 (在内存中完成，不写入文件)
        temp_yaml_data = root_data.copy() # 使用拷贝防止修改原始字典
        
        # 动态设置评估所需的键
        temp_yaml_data['path'] = base_path_abs  # <--- FIX: 使用绝对路径
        temp_yaml_data['test'] = test_path      # <--- FIX: 设置当前测试集路径到 'test' 键
        
        # 移除所有 'test_XX' 键，只保留通用的 'test' 键
        for key in list(temp_yaml_data.keys()):
            if key.startswith('test_'):
                temp_yaml_data.pop(key)


        # 2.2 执行评估 (直接传递字典)
        try:
            metrics = run_evaluation(
                weights_path=str(weights_path),
                data_dict=temp_yaml_data,  # <--- 直接传递字典
                subset_name=subset_name,
                project_dir=args.project,
                imgsz=args.imgsz,
                batch=args.batch,
                conf=args.conf,
                iou=args.iou,
                save_labels=args.save_labels,
                out_label_dir=args.out_label_dir,
                no_clear_out=False
            )
            
            # 2.3 收集结果
            if metrics:
                row = [subset_name]
                for header in METRICS_HEADERS:
                    key = f'metrics/{header}'
                    row.append(f"{metrics.get(key, 'N/A'):.4f}" if isinstance(metrics.get(key), float) else metrics.get(key, 'N/A'))
                sweep_results.append(row)
                
        except Exception as e:
            # 打印详细的评估失败信息
            print(f"\n[ERROR] 评估 {subset_name} 失败！详细信息如下:")
            print(f"  - 错误类型/信息: {type(e).__name__}: {e}")
            print(f"  - 评估字典内容: {json.dumps(temp_yaml_data, indent=2)}")
            
            sweep_results.append([subset_name] + ['ERROR'] * len(METRICS_HEADERS))

    # 3. 打印汇总结果
    print("\n" + "="*80)
    print("                🎉 鲁棒性评估结果汇总 (Gaussian Noise) 🎉")
    print("="*80)
    
    headers = ["Subset Name"] + [h.replace('(B)', '') for h in METRICS_HEADERS]
    print(tabulate(sweep_results, headers=headers, tablefmt="fancy_grid"))

    # 不再需要清理临时文件
    print("\n[Done] 所有噪声等级的评估已完成。")
    # 退出，确保不会继续执行后续代码（在命令行环境中）
    sys.exit(0)


if __name__ == "__main__":
    main()