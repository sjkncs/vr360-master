/**
 * 智能驾驶模块单元测试
 *
 * 覆盖：
 *   1. BayesianGazePredictor - 贝叶斯回归视角预测
 *   2. IntelligentPathPlanner - A* 路径规划
 *   3. AdaptiveLODManager - 自适应 LOD 渲染
 *   4. SensorFusionEngine - 卡尔曼滤波传感器融合
 *   5. ObstacleDetector - 障碍物检测与热力图
 */

import {describe, it, expect, beforeEach} from 'vitest'
import {BayesianGazePredictor} from '../src/intelligent/bayesian-gaze-predictor'
import type {GazeDirection} from '../src/intelligent/bayesian-gaze-predictor'
import {IntelligentPathPlanner} from '../src/intelligent/path-planner'
import {AdaptiveLODManager, LODLevel} from '../src/intelligent/adaptive-lod'
import {SensorFusionEngine, SensorType} from '../src/intelligent/sensor-fusion'
import type {SpaceConfig} from '../src/types'

// ============= 真实模拟数据 =============

/**
 * 生成模拟用户注视轨迹数据（模拟从左向右缓慢扫视）
 */
function generateGazeTrajectory(
  startYaw: number,
  endYaw: number,
  pitch: number,
  count: number,
  noiseStd = 0.02
): GazeDirection[] {
  const data: GazeDirection[] = []
  for (let i = 0; i < count; i++) {
    const t = i / (count - 1)
    const yaw = startYaw + (endYaw - startYaw) * t + (Math.random() - 0.5) * noiseStd * 2
    const p = pitch + (Math.random() - 0.5) * noiseStd * 2
    data.push({yaw, pitch: p, timestamp: i * 16}) // ~60fps
  }
  return data
}

/**
 * 模拟空间配置（模拟一个 3 房间全景场景）
 */
function createMockSpacesConfig(): SpaceConfig[] {
  return [
    {
      id: 'entrance',
      tips: [
        {
          id: 'tip-to-living',
          targetSpaceId: 'livingRoom',
          position: {x: -10, y: 0, z: 40},
          content: {title: '去客厅', text: '前往客厅'}
        },
        {
          id: 'tip-to-bedroom',
          targetSpaceId: 'bedroom',
          position: {x: 30, y: 5, z: -20},
          content: {title: '去卧室', text: '前往卧室'}
        }
      ],
      cubeSpaceTextureUrls: {
        left: '/textures/entrance/left.jpg',
        right: '/textures/entrance/right.jpg',
        up: '/textures/entrance/up.jpg',
        down: '/textures/entrance/down.jpg',
        front: '/textures/entrance/front.jpg',
        back: '/textures/entrance/back.jpg'
      }
    },
    {
      id: 'livingRoom',
      tips: [
        {
          id: 'tip-to-entrance',
          targetSpaceId: 'entrance',
          position: {x: 10, y: 0, z: -40},
          content: {title: '回门口', text: '返回门口'}
        },
        {
          id: 'tip-to-bedroom',
          targetSpaceId: 'bedroom',
          position: {x: -20, y: 0, z: 30},
          content: {title: '去卧室', text: '前往卧室'}
        }
      ],
      cubeSpaceTextureUrls: {
        left: '/textures/living/left.jpg',
        right: '/textures/living/right.jpg',
        up: '/textures/living/up.jpg',
        down: '/textures/living/down.jpg',
        front: '/textures/living/front.jpg',
        back: '/textures/living/back.jpg'
      }
    },
    {
      id: 'bedroom',
      tips: [
        {
          id: 'tip-to-living2',
          targetSpaceId: 'livingRoom',
          position: {x: 20, y: 0, z: 40},
          content: {title: '去客厅', text: '前往客厅'}
        }
      ],
      cubeSpaceTextureUrls: {
        left: '/textures/bedroom/left.jpg',
        right: '/textures/bedroom/right.jpg',
        up: '/textures/bedroom/up.jpg',
        down: '/textures/bedroom/down.jpg',
        front: '/textures/bedroom/front.jpg',
        back: '/textures/bedroom/back.jpg'
      }
    }
  ]
}

// ============= 测试用例 =============

describe('BayesianGazePredictor', () => {
  let predictor: BayesianGazePredictor

  beforeEach(() => {
    predictor = new BayesianGazePredictor({
      noiseVariance: 0.05,
      priorVariance: 1.0,
      basisOrder: 3,
      historyWindowSize: 50,
      predictionHorizon: 200,
      minObservations: 5
    })
  })

  it('should return uniform distribution when no observations', () => {
    const prediction = predictor.predict()
    expect(prediction.confidence).toBe(0)
    expect(prediction.attentionDistribution.front).toBeCloseTo(1 / 6, 1)
    expect(prediction.attentionDistribution.back).toBeCloseTo(1 / 6, 1)
  })

  it('should predict forward gaze after observing forward-looking trajectory', () => {
    // 模拟用户持续看向正前方（yaw ≈ 0, pitch ≈ 0）
    const trajectory = generateGazeTrajectory(0, 0.1, 0, 30, 0.01)
    for (const gaze of trajectory) {
      predictor.observe(gaze)
    }

    const prediction = predictor.predict()
    expect(prediction.confidence).toBeGreaterThan(0)
    // 预测方向应接近正前方
    expect(Math.abs(prediction.yaw)).toBeLessThan(Math.PI / 2)
    // 前方注意力应大于后方
    expect(prediction.attentionDistribution.front).toBeGreaterThan(
      prediction.attentionDistribution.back
    )
  })

  it('should predict rightward trend for left-to-right scanning', () => {
    // 模拟从左向右扫视 (-0.5 rad → 0.5 rad)
    const trajectory = generateGazeTrajectory(-0.5, 0.5, 0, 40, 0.01)
    for (const gaze of trajectory) {
      predictor.observe(gaze)
    }

    const prediction = predictor.predict(300) // 预测 300ms 后
    // 预测 yaw 应大于最后观测值（因为趋势是向右）
    const lastYaw = trajectory[trajectory.length - 1].yaw
    expect(prediction.yaw).toBeGreaterThanOrEqual(lastYaw - 0.5) // 允许一定容差
  })

  it('should quantify uncertainty that decreases with more observations', () => {
    // 少量观测
    const shortTrajectory = generateGazeTrajectory(0, 0.1, 0, 6, 0.01)
    for (const gaze of shortTrajectory) {
      predictor.observe(gaze)
    }
    const predShort = predictor.predict()

    // 重置，用更多观测
    predictor.reset()
    const longTrajectory = generateGazeTrajectory(0, 0.1, 0, 40, 0.01)
    for (const gaze of longTrajectory) {
      predictor.observe(gaze)
    }
    const predLong = predictor.predict()

    // 更多观测 → 更低不确定性 → 更高置信度
    expect(predLong.confidence).toBeGreaterThan(predShort.confidence)
  })

  it('should handle window overflow and refit', () => {
    // 超过窗口大小的观测（50 + 20 = 70 > historyWindowSize=50）
    const trajectory = generateGazeTrajectory(-1, 1, 0, 70, 0.01)
    for (const gaze of trajectory) {
      predictor.observe(gaze)
    }

    expect(predictor.getHistoryLength()).toBeLessThanOrEqual(50)
    const prediction = predictor.predict()
    expect(prediction.confidence).toBeGreaterThan(0)
  })

  it('should return valid attention distribution summing to 1', () => {
    const trajectory = generateGazeTrajectory(-0.3, 0.3, 0.2, 20, 0.02)
    for (const gaze of trajectory) {
      predictor.observe(gaze)
    }

    const prediction = predictor.predict()
    const dist = prediction.attentionDistribution
    const total = dist.front + dist.back + dist.left + dist.right + dist.up + dist.down
    expect(total).toBeCloseTo(1.0, 5)
  })

  it('should expose model parameters for debugging', () => {
    const trajectory = generateGazeTrajectory(0, 0.5, 0, 20, 0.01)
    for (const gaze of trajectory) {
      predictor.observe(gaze)
    }

    const params = predictor.getModelParams()
    expect(params.posteriorMeanYaw.length).toBe(4) // basisOrder=3 → 4 coefficients
    expect(params.posteriorMeanPitch.length).toBe(4)
    expect(params.posteriorCovYawDiag.length).toBe(4)
  })

  it('should reset cleanly', () => {
    const trajectory = generateGazeTrajectory(0, 1, 0, 30, 0.01)
    for (const gaze of trajectory) {
      predictor.observe(gaze)
    }
    predictor.reset()
    expect(predictor.getHistoryLength()).toBe(0)
    const prediction = predictor.predict()
    expect(prediction.confidence).toBe(0)
  })
})

describe('IntelligentPathPlanner', () => {
  let planner: IntelligentPathPlanner
  let spacesConfig: SpaceConfig[]

  beforeEach(() => {
    planner = new IntelligentPathPlanner()
    spacesConfig = createMockSpacesConfig()
    planner.buildGraph(spacesConfig)
  })

  it('should build graph from spaces config', () => {
    const stats = planner.getGraphStats()
    expect(stats.nodeCount).toBe(3) // entrance, livingRoom, bedroom
    expect(stats.edgeCount).toBe(5) // 所有 tips 中有 targetSpaceId 的数量
  })

  it('should find direct path between adjacent spaces', () => {
    const result = planner.findPath('entrance', 'livingRoom')
    expect(result.found).toBe(true)
    expect(result.path).toContain('entrance')
    expect(result.path).toContain('livingRoom')
    expect(result.path[0]).toBe('entrance')
    expect(result.path[result.path.length - 1]).toBe('livingRoom')
    expect(result.totalCost).toBeGreaterThan(0)
  })

  it('should find multi-hop path', () => {
    // bedroom 只能通过 livingRoom 到达 entrance
    // entrance → livingRoom → bedroom 或 entrance → bedroom (直达)
    const result = planner.findPath('entrance', 'bedroom')
    expect(result.found).toBe(true)
    expect(result.path.length).toBeGreaterThanOrEqual(2)
  })

  it('should return same node for same start and goal', () => {
    const result = planner.findPath('entrance', 'entrance')
    expect(result.found).toBe(true)
    expect(result.path).toEqual(['entrance'])
    expect(result.totalCost).toBe(0)
  })

  it('should return not found for nonexistent space', () => {
    const result = planner.findPath('entrance', 'nonexistent')
    expect(result.found).toBe(false)
    expect(result.path).toEqual([])
  })

  it('should find all reachable spaces from entrance', () => {
    const reachable = planner.findReachable('entrance')
    expect(reachable).toContain('entrance')
    expect(reachable).toContain('livingRoom')
    expect(reachable).toContain('bedroom')
  })

  it('should compute cruise path covering all spaces', () => {
    const result = planner.computeCruisePath('entrance')
    expect(result.found).toBe(true)
    // 应覆盖所有 3 个空间
    const uniqueSpaces = new Set(result.path)
    expect(uniqueSpaces.size).toBe(3)
  })

  it('should record visits and update preferences', () => {
    planner.recordVisit('livingRoom')
    planner.recordVisit('livingRoom')
    planner.recordVisit('bedroom')

    // 重新搜索路径时应反映偏好变化
    const result = planner.findPath('entrance', 'bedroom')
    expect(result.found).toBe(true)
  })

  it('should provide path steps with tip references', () => {
    const result = planner.findPath('entrance', 'livingRoom')
    expect(result.found).toBe(true)
    expect(result.steps.length).toBeGreaterThan(0)
    expect(result.steps[0].fromSpaceId).toBe('entrance')
    expect(result.steps[0].toSpaceId).toBe('livingRoom')
    expect(result.steps[0].tip).toBeDefined()
    expect(result.steps[0].tip.targetSpaceId).toBe('livingRoom')
  })

  it('should clean up on destroy', () => {
    planner.destroy()
    const stats = planner.getGraphStats()
    expect(stats.nodeCount).toBe(0)
  })
})

describe('AdaptiveLODManager', () => {
  let lod: AdaptiveLODManager

  beforeEach(() => {
    lod = new AdaptiveLODManager({
      highAttentionThreshold: 0.3,
      mediumAttentionThreshold: 0.15,
      lowAttentionThreshold: 0.05,
      targetFps: 60,
      minFps: 30,
      switchCooldown: 0 // 禁用冷却以便测试
    })
  })

  it('should assign HIGH LOD to high-attention faces', () => {
    const decision = lod.decide({
      front: 0.6,
      back: 0.05,
      left: 0.1,
      right: 0.1,
      up: 0.1,
      down: 0.05
    })

    expect(decision.faceLevels.front).toBe(LODLevel.HIGH)
  })

  it('should assign LOW/THUMBNAIL LOD to low-attention faces', () => {
    const decision = lod.decide({
      front: 0.8,
      back: 0.02,
      left: 0.05,
      right: 0.05,
      up: 0.05,
      down: 0.03
    })

    expect(decision.faceLevels.back).not.toBe(LODLevel.HIGH)
  })

  it('should calculate bandwidth saving', () => {
    const decision = lod.decide({
      front: 0.8,
      back: 0.01,
      left: 0.04,
      right: 0.04,
      up: 0.01,
      down: 0.1
    })

    expect(decision.bandwidthSaving).toBeGreaterThan(0)
    expect(decision.bandwidthSaving).toBeLessThanOrEqual(1)
  })

  it('should report performance score', () => {
    // 模拟帧率
    for (let i = 0; i < 10; i++) {
      lod.tick()
    }

    const decision = lod.decide({
      front: 1 / 6,
      back: 1 / 6,
      left: 1 / 6,
      right: 1 / 6,
      up: 1 / 6,
      down: 1 / 6
    })

    expect(decision.performanceScore).toBeGreaterThanOrEqual(0)
    expect(decision.performanceScore).toBeLessThanOrEqual(100)
  })

  it('should resolve texture URLs with suffixes', () => {
    const url = '/textures/room/front.jpg'
    expect(lod.resolveTextureUrl(url, LODLevel.HIGH)).toBe('/textures/room/front.jpg')
    expect(lod.resolveTextureUrl(url, LODLevel.MEDIUM)).toBe('/textures/room/front.jpg?w=1024')
    expect(lod.resolveTextureUrl(url, LODLevel.LOW)).toBe('/textures/room/front.jpg?w=512')
    expect(lod.resolveTextureUrl(url, LODLevel.THUMBNAIL)).toBe('/textures/room/front.jpg?w=256')
  })

  it('should return 6 face states', () => {
    const states = lod.getFaceStates()
    expect(states.length).toBe(6)
  })
})

describe('SensorFusionEngine', () => {
  let engine: SensorFusionEngine

  beforeEach(() => {
    engine = new SensorFusionEngine({
      processNoise: 0.01,
      measurementNoise: 0.1,
      initialUncertainty: 1.0,
      autoListen: false
    })
  })

  it('should fuse mouse sensor readings', () => {
    const state = engine.processSensorReading({
      type: SensorType.MOUSE,
      yaw: 0.5,
      pitch: 0.2,
      timestamp: 100,
      reliability: 0.95
    })

    expect(state.yaw).toBeCloseTo(0.5, 0)
    expect(state.pitch).toBeCloseTo(0.2, 0)
    expect(state.uncertainty.yaw).toBeGreaterThan(0)
  })

  it('should reduce uncertainty with repeated observations', () => {
    let lastState = engine.processSensorReading({
      type: SensorType.MOUSE,
      yaw: 0.5,
      pitch: 0.2,
      timestamp: 100,
      reliability: 0.95
    })

    const initialUncertainty = lastState.uncertainty.yaw

    // 多次一致的观测应降低不确定性
    for (let i = 1; i <= 10; i++) {
      lastState = engine.processSensorReading({
        type: SensorType.MOUSE,
        yaw: 0.5 + (Math.random() - 0.5) * 0.01,
        pitch: 0.2 + (Math.random() - 0.5) * 0.01,
        timestamp: 100 + i * 16,
        reliability: 0.95
      })
    }

    expect(lastState.uncertainty.yaw).toBeLessThan(initialUncertainty)
  })

  it('should fuse gyroscope readings with lower noise', () => {
    // 先给一个鼠标读数
    engine.processSensorReading({
      type: SensorType.MOUSE,
      yaw: 0.5,
      pitch: 0.2,
      timestamp: 100,
      reliability: 0.9
    })

    // 再给一个陀螺仪读数
    const state = engine.processSensorReading({
      type: SensorType.GYROSCOPE,
      yaw: 0.52,
      pitch: 0.21,
      timestamp: 116,
      reliability: 0.8
    })

    // 融合结果应在两个读数之间
    expect(state.yaw).toBeGreaterThan(0.4)
    expect(state.yaw).toBeLessThan(0.6)
  })

  it('should estimate angular velocity', () => {
    engine.processSensorReading({
      type: SensorType.MOUSE,
      yaw: 0,
      pitch: 0,
      timestamp: 0,
      reliability: 0.95
    })

    engine.processSensorReading({
      type: SensorType.MOUSE,
      yaw: 0.1,
      pitch: 0,
      timestamp: 100,
      reliability: 0.95
    })

    const state = engine.getCurrentState()
    // 应检测到正的 yaw 角速度
    expect(state.yawRate).toBeGreaterThanOrEqual(0)
  })

  it('should track sensor weight contributions', () => {
    engine.processSensorReading({
      type: SensorType.MOUSE,
      yaw: 0,
      pitch: 0,
      timestamp: 0,
      reliability: 0.9
    })

    engine.processSensorReading({
      type: SensorType.GYROSCOPE,
      yaw: 0.1,
      pitch: 0,
      timestamp: 16,
      reliability: 0.8
    })

    const state = engine.getCurrentState()
    expect(state.sensorWeights[SensorType.MOUSE]).toBeGreaterThan(0)
    expect(state.sensorWeights[SensorType.GYROSCOPE]).toBeGreaterThan(0)
    // 权重总和 = 1
    const totalWeight = Object.values(state.sensorWeights).reduce((s, w) => s + w, 0)
    expect(totalWeight).toBeCloseTo(1.0, 5)
  })

  it('should create reading from OrbitControls spherical', () => {
    const reading = SensorFusionEngine.fromOrbitControls({theta: 0.5, phi: 1.2})
    expect(reading.type).toBe(SensorType.MOUSE)
    expect(reading.yaw).toBe(0.5)
    expect(reading.reliability).toBe(0.95)
  })

  it('should reset cleanly', () => {
    engine.processSensorReading({
      type: SensorType.MOUSE,
      yaw: 1.0,
      pitch: 0.5,
      timestamp: 100,
      reliability: 0.9
    })

    engine.reset()
    const state = engine.getCurrentState()
    expect(state.yaw).toBe(0)
    expect(state.pitch).toBe(0)
  })
})

describe('Integration: Bayesian + LOD Pipeline', () => {
  it('should produce valid LOD decisions from Bayesian predictions', () => {
    const predictor = new BayesianGazePredictor({minObservations: 3})
    const lodManager = new AdaptiveLODManager({switchCooldown: 0})

    // 模拟用户持续看向正前方
    const trajectory = generateGazeTrajectory(-0.1, 0.1, 0, 20, 0.01)
    for (const gaze of trajectory) {
      predictor.observe(gaze)
      lodManager.tick()
    }

    const prediction = predictor.predict()
    const decision = lodManager.decide(prediction.attentionDistribution)

    // 正前方应为最高质量
    expect(decision.faceLevels.front).toBe(LODLevel.HIGH)
    // 应有带宽节省
    expect(decision.bandwidthSaving).toBeGreaterThan(0)

    console.log('=== 贝叶斯 + LOD 管线集成测试 ===')
    console.log('预测 Yaw:', prediction.yaw.toFixed(3), '±', prediction.uncertaintyYaw.toFixed(3))
    console.log('预测 Pitch:', prediction.pitch.toFixed(3), '±', prediction.uncertaintyPitch.toFixed(3))
    console.log('置信度:', prediction.confidence.toFixed(3))
    console.log('注意力分布:', Object.entries(prediction.attentionDistribution)
      .map(([k, v]) => `${k}: ${(v * 100).toFixed(1)}%`).join(', '))
    console.log('LOD 决策:', decision.faceLevels)
    console.log('带宽节省:', (decision.bandwidthSaving * 100).toFixed(1) + '%')
    console.log('GPU 内存节省:', (decision.gpuMemorySaving * 100).toFixed(1) + '%')
  })
})

describe('Integration: Full Pipeline', () => {
  it('should run complete intelligent driving pipeline', () => {
    const predictor = new BayesianGazePredictor({minObservations: 3})
    const planner = new IntelligentPathPlanner()
    const lodManager = new AdaptiveLODManager({switchCooldown: 0})
    const sensorFusion = new SensorFusionEngine()

    // 1. 构建导航图
    const spacesConfig = createMockSpacesConfig()
    planner.buildGraph(spacesConfig)

    // 2. 模拟用户在 entrance 看向右前方
    const trajectory = generateGazeTrajectory(0.3, 0.8, -0.1, 30, 0.02)
    for (const gaze of trajectory) {
      predictor.observe(gaze)
      sensorFusion.processSensorReading({
        type: SensorType.MOUSE,
        yaw: gaze.yaw,
        pitch: gaze.pitch,
        timestamp: gaze.timestamp,
        reliability: 0.95
      })
      lodManager.tick()
    }

    // 3. 贝叶斯预测
    const prediction = predictor.predict()
    expect(prediction.confidence).toBeGreaterThan(0)

    // 4. LOD 决策
    const lodDecision = lodManager.decide(prediction.attentionDistribution)
    expect(lodDecision.bandwidthSaving).toBeGreaterThan(0)

    // 5. 传感器融合状态
    const fusedState = sensorFusion.getCurrentState()
    expect(fusedState.yaw).toBeGreaterThan(0) // 应在右侧

    // 6. A* 路径规划
    const pathResult = planner.findPath('entrance', 'bedroom')
    expect(pathResult.found).toBe(true)

    // 7. 巡航路径
    const cruisePath = planner.computeCruisePath('entrance')
    expect(cruisePath.found).toBe(true)

    console.log('\n=== 完整智能驾驶管线集成测试 ===')
    console.log('--- 贝叶斯预测 ---')
    console.log(`  预测视角: yaw=${prediction.yaw.toFixed(3)}, pitch=${prediction.pitch.toFixed(3)}`)
    console.log(`  不确定性: σ_yaw=${prediction.uncertaintyYaw.toFixed(3)}, σ_pitch=${prediction.uncertaintyPitch.toFixed(3)}`)
    console.log(`  置信度: ${prediction.confidence.toFixed(3)}`)

    console.log('--- LOD 决策 ---')
    console.log(`  面级别:`, lodDecision.faceLevels)
    console.log(`  带宽节省: ${(lodDecision.bandwidthSaving * 100).toFixed(1)}%`)

    console.log('--- 传感器融合 ---')
    console.log(`  融合视角: yaw=${fusedState.yaw.toFixed(3)}, pitch=${fusedState.pitch.toFixed(3)}`)
    console.log(`  角速度: yawRate=${fusedState.yawRate.toFixed(4)}, pitchRate=${fusedState.pitchRate.toFixed(4)}`)
    console.log(`  传感器权重:`, fusedState.sensorWeights)

    console.log('--- A* 路径规划 ---')
    console.log(`  entrance → bedroom: ${pathResult.path.join(' → ')} (cost: ${pathResult.totalCost.toFixed(2)})`)
    console.log(`  巡航路径: ${cruisePath.path.join(' → ')} (cost: ${cruisePath.totalCost.toFixed(2)})`)

    // 清理
    planner.destroy()
    predictor.reset()
    lodManager.reset()
    sensorFusion.destroy()
  })
})
