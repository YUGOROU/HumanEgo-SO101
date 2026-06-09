# -*- coding: utf-8 -*-
"""
iphone — HumanEgo フォークの iPhone (Record3D + LiDAR) 入力アダプタ群。

Aria 実機の代わりに iPhone 16 Pro を固定俯瞰で用い、Record3D が出力する
RGB + LiDAR 深度 を HumanEgo の前処理パイプライン (RobotPreprocess /
DepthLifter / MediaPipeHands 系) が消費できるセッションディレクトリ形式へ
変換する。収録運用は「固定俯瞰」で確定済み (Docs/aria_dependency_map.md §4.5)。
"""
