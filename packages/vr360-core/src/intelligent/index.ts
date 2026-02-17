/**
 * 智能驾驶模块入口
 *
 * 提供自动驾驶/智能驾驶相关的核心算法：
 *   - BayesianGazePredictor: 贝叶斯回归视角预测
 *   - IntelligentPathPlanner: A* 智能路径规划
 *   - AdaptiveLODManager: 自适应 LOD 渲染管理
 *   - SensorFusionEngine: 卡尔曼滤波传感器融合
 *   - ObstacleDetector: 障碍物检测与热力图生成
 */

export {BayesianGazePredictor} from './bayesian-gaze-predictor'
export type {
  GazeDirection,
  GazePrediction,
  AttentionDistribution,
  BayesianGazePredictorOptions
} from './bayesian-gaze-predictor'

export {IntelligentPathPlanner} from './path-planner'
export type {
  GraphNode,
  EdgeWeight,
  PathResult,
  PathStep,
  AutoCruiseOptions,
  PathPlannerOptions
} from './path-planner'

export {AdaptiveLODManager, LODLevel} from './adaptive-lod'
export type {
  FaceDirection,
  FaceLODState,
  LODDecision,
  TextureUrlResolver,
  AdaptiveLODOptions
} from './adaptive-lod'

export {SensorFusionEngine, SensorType} from './sensor-fusion'
export type {
  SensorReading,
  FusedState,
  SensorFusionOptions
} from './sensor-fusion'

export {ObstacleDetector, ObstacleType} from './obstacle-detector'
export type {
  DetectedObstacle,
  HeatmapPoint,
  HeatmapGrid,
  SafetyAssessment,
  ObstacleDetectorOptions
} from './obstacle-detector'
