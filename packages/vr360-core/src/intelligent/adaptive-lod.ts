/**
 * 自适应 LOD (Level of Detail) 渲染管理器
 *
 * 基于贝叶斯视角预测的注意力概率分布，动态调整各方向纹理质量。
 * 应用场景：自动驾驶全景感知中的计算资源优化、带宽自适应
 *
 * 策略:
 *   - 注视区域 (attention > 0.3): 高分辨率纹理
 *   - 边缘区域 (0.1 < attention <= 0.3): 中等分辨率
 *   - 背面区域 (attention <= 0.1): 低分辨率或延迟加载
 *
 * 结合帧率监控实现动态降级/升级
 */

import type {AttentionDistribution} from './bayesian-gaze-predictor'

/**
 * LOD 级别
 */
export enum LODLevel {
  /** 最高质量 - 原始分辨率 */
  HIGH = 'high',
  /** 中等质量 - 50% 分辨率 */
  MEDIUM = 'medium',
  /** 低质量 - 25% 分辨率 */
  LOW = 'low',
  /** 最低质量 - 12.5% 分辨率（缩略图） */
  THUMBNAIL = 'thumbnail'
}

/**
 * 面方向类型
 */
export type FaceDirection = 'front' | 'back' | 'left' | 'right' | 'up' | 'down'

/**
 * 每个面的 LOD 状态
 */
export type FaceLODState = {
  direction: FaceDirection
  currentLevel: LODLevel
  targetLevel: LODLevel
  attention: number
  isLoading: boolean
  lastUpdateTime: number
}

/**
 * LOD 决策结果
 */
export type LODDecision = {
  /** 每个面的 LOD 级别 */
  faceLevels: Record<FaceDirection, LODLevel>
  /** 预计节省的带宽百分比 */
  bandwidthSaving: number
  /** 预计节省的 GPU 内存百分比 */
  gpuMemorySaving: number
  /** 当前帧率 */
  currentFps: number
  /** 性能评分 0~100 */
  performanceScore: number
}

/**
 * 纹理 URL 生成器
 * 根据 LOD 级别返回不同分辨率的纹理 URL
 */
export type TextureUrlResolver = (originalUrl: string, level: LODLevel) => string

/**
 * 自适应 LOD 配置
 */
export type AdaptiveLODOptions = {
  /** 注意力阈值 - 高质量 */
  highAttentionThreshold?: number
  /** 注意力阈值 - 中等质量 */
  mediumAttentionThreshold?: number
  /** 注意力阈值 - 低质量 */
  lowAttentionThreshold?: number
  /** 目标帧率 */
  targetFps?: number
  /** 帧率下限（低于此值强制降级） */
  minFps?: number
  /** LOD 切换的最小间隔时间（ms） */
  switchCooldown?: number
  /** 纹理 URL 分辨率后缀映射 */
  resolutionSuffixes?: Record<LODLevel, string>
  /** 自定义纹理 URL 解析器 */
  textureUrlResolver?: TextureUrlResolver
}

/**
 * 帧率监控器
 */
class FpsMonitor {
  private frameTimes: number[] = []
  private maxSamples: number
  private lastFrameTime = 0

  constructor(maxSamples = 60) {
    this.maxSamples = maxSamples
  }

  /**
   * 记录一帧
   */
  tick(): void {
    const now = performance.now()
    if (this.lastFrameTime > 0) {
      const deltaMs = now - this.lastFrameTime
      this.frameTimes.push(deltaMs)
      if (this.frameTimes.length > this.maxSamples) {
        this.frameTimes.shift()
      }
    }
    this.lastFrameTime = now
  }

  /**
   * 获取当前平均帧率
   */
  getFps(): number {
    if (this.frameTimes.length === 0) return 60
    const avgDelta = this.frameTimes.reduce((sum, t) => sum + t, 0) / this.frameTimes.length
    return avgDelta > 0 ? 1000 / avgDelta : 60
  }

  /**
   * 获取帧时间的标准差（抖动指标）
   */
  getJitter(): number {
    if (this.frameTimes.length < 2) return 0
    const avg = this.frameTimes.reduce((sum, t) => sum + t, 0) / this.frameTimes.length
    const variance = this.frameTimes.reduce((sum, t) => sum + (t - avg) ** 2, 0) / this.frameTimes.length
    return Math.sqrt(variance)
  }

  /**
   * 获取最低帧率（最近 N 帧中的最差表现）
   */
  getMinFps(): number {
    if (this.frameTimes.length === 0) return 60
    const maxDelta = Math.max(...this.frameTimes)
    return maxDelta > 0 ? 1000 / maxDelta : 60
  }

  reset(): void {
    this.frameTimes = []
    this.lastFrameTime = 0
  }
}

/**
 * 自适应 LOD 渲染管理器
 */
export class AdaptiveLODManager {
  private options: Required<Omit<AdaptiveLODOptions, 'textureUrlResolver'>> & {
    textureUrlResolver?: TextureUrlResolver
  }
  private fpsMonitor: FpsMonitor
  private faceStates: Map<FaceDirection, FaceLODState>
  private performanceHistory: number[] = []

  /** LOD 级别对应的相对 GPU 开销 (0~1) */
  private static readonly LOD_COST: Record<LODLevel, number> = {
    [LODLevel.HIGH]: 1.0,
    [LODLevel.MEDIUM]: 0.5,
    [LODLevel.LOW]: 0.25,
    [LODLevel.THUMBNAIL]: 0.125
  }

  /** 所有面方向 */
  private static readonly ALL_FACES: FaceDirection[] = ['front', 'back', 'left', 'right', 'up', 'down']

  constructor(options: AdaptiveLODOptions = {}) {
    this.options = {
      highAttentionThreshold: options.highAttentionThreshold ?? 0.3,
      mediumAttentionThreshold: options.mediumAttentionThreshold ?? 0.15,
      lowAttentionThreshold: options.lowAttentionThreshold ?? 0.05,
      targetFps: options.targetFps ?? 60,
      minFps: options.minFps ?? 30,
      switchCooldown: options.switchCooldown ?? 500,
      resolutionSuffixes: options.resolutionSuffixes ?? {
        [LODLevel.HIGH]: '',
        [LODLevel.MEDIUM]: '?w=1024',
        [LODLevel.LOW]: '?w=512',
        [LODLevel.THUMBNAIL]: '?w=256'
      },
      textureUrlResolver: options.textureUrlResolver
    }

    this.fpsMonitor = new FpsMonitor()

    // 初始化所有面的 LOD 状态
    this.faceStates = new Map()
    for (const face of AdaptiveLODManager.ALL_FACES) {
      this.faceStates.set(face, {
        direction: face,
        currentLevel: LODLevel.MEDIUM,
        targetLevel: LODLevel.MEDIUM,
        attention: 1 / 6,
        isLoading: false,
        lastUpdateTime: 0
      })
    }
  }

  /**
   * 每帧调用 - 更新帧率监控
   */
  public tick(): void {
    this.fpsMonitor.tick()
  }

  /**
   * 根据注意力分布和帧率决定各面 LOD 级别
   * @param attention 注意力概率分布（来自贝叶斯预测器）
   * @returns LOD 决策结果
   */
  public decide(attention: AttentionDistribution): LODDecision {
    const currentFps = this.fpsMonitor.getFps()
    const performanceScore = this.computePerformanceScore(currentFps)

    // 更新性能历史
    this.performanceHistory.push(performanceScore)
    if (this.performanceHistory.length > 120) this.performanceHistory.shift()

    const now = Date.now()
    const faceLevels: Record<FaceDirection, LODLevel> = {} as Record<FaceDirection, LODLevel>

    for (const face of AdaptiveLODManager.ALL_FACES) {
      const state = this.faceStates.get(face)!
      state.attention = attention[face]

      // 基于注意力的基础 LOD 决策
      let targetLevel = this.attentionToLOD(attention[face])

      // 性能压力下的动态降级
      if (currentFps < this.options.minFps) {
        targetLevel = this.degradeLevel(targetLevel)
      } else if (currentFps < this.options.targetFps * 0.8) {
        // 帧率偏低时，对低注意力面降级
        if (attention[face] < this.options.mediumAttentionThreshold) {
          targetLevel = this.degradeLevel(targetLevel)
        }
      }

      // 冷却时间检查
      if (
        targetLevel !== state.currentLevel &&
        now - state.lastUpdateTime >= this.options.switchCooldown
      ) {
        state.targetLevel = targetLevel
        state.currentLevel = targetLevel
        state.lastUpdateTime = now
      }

      faceLevels[face] = state.currentLevel
    }

    // 计算节省比例
    const bandwidthSaving = this.computeBandwidthSaving(faceLevels)
    const gpuMemorySaving = this.computeGPUMemorySaving(faceLevels)

    return {
      faceLevels,
      bandwidthSaving,
      gpuMemorySaving,
      currentFps,
      performanceScore
    }
  }

  /**
   * 根据注意力值映射到 LOD 级别
   */
  private attentionToLOD(attention: number): LODLevel {
    if (attention >= this.options.highAttentionThreshold) return LODLevel.HIGH
    if (attention >= this.options.mediumAttentionThreshold) return LODLevel.MEDIUM
    if (attention >= this.options.lowAttentionThreshold) return LODLevel.LOW
    return LODLevel.THUMBNAIL
  }

  /**
   * 降级一个级别
   */
  private degradeLevel(level: LODLevel): LODLevel {
    switch (level) {
      case LODLevel.HIGH:
        return LODLevel.MEDIUM
      case LODLevel.MEDIUM:
        return LODLevel.LOW
      case LODLevel.LOW:
        return LODLevel.THUMBNAIL
      default:
        return LODLevel.THUMBNAIL
    }
  }

  /**
   * 计算性能评分 (0~100)
   */
  private computePerformanceScore(currentFps: number): number {
    const fpsRatio = Math.min(currentFps / this.options.targetFps, 1)
    const jitter = this.fpsMonitor.getJitter()
    const jitterPenalty = Math.min(jitter / 10, 0.3) // 最多扣 30 分
    return Math.max(0, Math.min(100, fpsRatio * 100 - jitterPenalty * 100))
  }

  /**
   * 计算带宽节省百分比
   */
  private computeBandwidthSaving(faceLevels: Record<FaceDirection, LODLevel>): number {
    let totalCost = 0
    for (const face of AdaptiveLODManager.ALL_FACES) {
      totalCost += AdaptiveLODManager.LOD_COST[faceLevels[face]]
    }
    // 全高质量总开销 = 6.0
    return 1 - totalCost / 6.0
  }

  /**
   * 计算 GPU 内存节省百分比
   */
  private computeGPUMemorySaving(faceLevels: Record<FaceDirection, LODLevel>): number {
    // GPU 内存与纹理分辨率的平方成正比
    let totalCost = 0
    for (const face of AdaptiveLODManager.ALL_FACES) {
      const cost = AdaptiveLODManager.LOD_COST[faceLevels[face]]
      totalCost += cost * cost // 平方关系
    }
    return 1 - totalCost / 6.0
  }

  /**
   * 解析纹理 URL（根据 LOD 级别添加分辨率后缀）
   * @param originalUrl 原始纹理 URL
   * @param level LOD 级别
   * @returns 对应分辨率的纹理 URL
   */
  public resolveTextureUrl(originalUrl: string, level: LODLevel): string {
    if (this.options.textureUrlResolver) {
      return this.options.textureUrlResolver(originalUrl, level)
    }
    const suffix = this.options.resolutionSuffixes[level]
    return originalUrl + suffix
  }

  /**
   * 获取当前帧率
   */
  public getCurrentFps(): number {
    return this.fpsMonitor.getFps()
  }

  /**
   * 获取所有面的 LOD 状态
   */
  public getFaceStates(): FaceLODState[] {
    return Array.from(this.faceStates.values())
  }

  /**
   * 获取平均性能评分
   */
  public getAveragePerformance(): number {
    if (this.performanceHistory.length === 0) return 100
    return this.performanceHistory.reduce((sum, s) => sum + s, 0) / this.performanceHistory.length
  }

  /**
   * 重置
   */
  public reset(): void {
    this.fpsMonitor.reset()
    this.performanceHistory = []
    for (const [, state] of this.faceStates) {
      state.currentLevel = LODLevel.MEDIUM
      state.targetLevel = LODLevel.MEDIUM
      state.attention = 1 / 6
      state.isLoading = false
      state.lastUpdateTime = 0
    }
  }
}
