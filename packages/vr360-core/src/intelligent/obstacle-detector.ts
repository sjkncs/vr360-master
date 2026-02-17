/**
 * 障碍物检测与热力图生成器
 *
 * 模拟自动驾驶中的目标检测和场景理解：
 *   1. 基于 Raycasting 的空间障碍物探测
 *   2. 用户注意力热力图生成（基于历史视角数据）
 *   3. 安全区域/危险区域标注
 *   4. 场景语义分析
 *
 * 应用场景：自动驾驶全景环境中的障碍物识别、注意力分析、安全评估
 */

import * as THREE from 'three'

/**
 * 探测到的障碍物信息
 */
export type DetectedObstacle = {
  /** 唯一标识 */
  id: string
  /** 3D 位置 */
  position: THREE.Vector3
  /** 距离相机的距离 */
  distance: number
  /** 障碍物类型 */
  type: ObstacleType
  /** 危险等级 0~1 */
  dangerLevel: number
  /** 探测方向 (yaw, pitch) */
  direction: {yaw: number; pitch: number}
  /** 所在面 */
  face: 'front' | 'back' | 'left' | 'right' | 'up' | 'down'
  /** 探测时间戳 */
  timestamp: number
}

/**
 * 障碍物类型
 */
export enum ObstacleType {
  /** 静态物体（墙壁、家具等） */
  STATIC = 'static',
  /** 可交互物体（门、按钮等） */
  INTERACTIVE = 'interactive',
  /** 导航点（可跳转的空间入口） */
  NAVIGATION = 'navigation',
  /** 兴趣点（标注信息） */
  POINT_OF_INTEREST = 'poi',
  /** 未知 */
  UNKNOWN = 'unknown'
}

/**
 * 热力图数据点
 */
export type HeatmapPoint = {
  /** 球坐标 - 水平角 */
  yaw: number
  /** 球坐标 - 垂直角 */
  pitch: number
  /** 热度值 0~1 */
  intensity: number
  /** 累计注视时间（ms） */
  gazeTime: number
  /** 访问次数 */
  visitCount: number
}

/**
 * 热力图网格
 */
export type HeatmapGrid = {
  /** 水平分辨率 */
  yawResolution: number
  /** 垂直分辨率 */
  pitchResolution: number
  /** 网格数据 [pitchIndex][yawIndex] */
  data: number[][]
  /** 最大热度值 */
  maxIntensity: number
  /** 总注视时间 */
  totalGazeTime: number
}

/**
 * 安全评估结果
 */
export type SafetyAssessment = {
  /** 总体安全分数 0~100 */
  overallScore: number
  /** 各方向安全分数 */
  directionalScores: Record<string, number>
  /** 检测到的危险数量 */
  dangerCount: number
  /** 安全建议 */
  recommendations: string[]
  /** 障碍物密度（每弧度） */
  obstacleDensity: number
}

/**
 * 障碍物检测配置
 */
export type ObstacleDetectorOptions = {
  /** 射线探测密度（每个维度的射线数） */
  rayDensity?: number
  /** 最大探测距离 */
  maxDistance?: number
  /** 危险距离阈值 */
  dangerDistanceThreshold?: number
  /** 热力图网格分辨率 */
  heatmapResolution?: number
  /** 注视时间衰减因子（每秒衰减比例） */
  gazeDecayFactor?: number
}

/**
 * 障碍物检测与热力图生成器
 */
export class ObstacleDetector {
  private options: Required<ObstacleDetectorOptions>
  private raycaster: THREE.Raycaster
  private detectedObstacles: Map<string, DetectedObstacle> = new Map()

  /** 热力图累积数据 */
  private heatmapAccumulator: number[][] = []
  private gazeTimeAccumulator: number[][] = []
  private visitCountAccumulator: number[][] = []

  /** 上次更新时间 */
  private lastGazeUpdateTime = 0

  constructor(options: ObstacleDetectorOptions = {}) {
    this.options = {
      rayDensity: options.rayDensity ?? 16,
      maxDistance: options.maxDistance ?? 100,
      dangerDistanceThreshold: options.dangerDistanceThreshold ?? 5,
      heatmapResolution: options.heatmapResolution ?? 36,
      gazeDecayFactor: options.gazeDecayFactor ?? 0.95
    }

    this.raycaster = new THREE.Raycaster()
    this.raycaster.far = this.options.maxDistance

    this.initHeatmapGrid()
  }

  /**
   * 初始化热力图网格
   */
  private initHeatmapGrid(): void {
    const res = this.options.heatmapResolution
    this.heatmapAccumulator = Array.from({length: res}, () => Array(res * 2).fill(0))
    this.gazeTimeAccumulator = Array.from({length: res}, () => Array(res * 2).fill(0))
    this.visitCountAccumulator = Array.from({length: res}, () => Array(res * 2).fill(0))
  }

  /**
   * 执行全方位障碍物扫描
   * @param camera 相机
   * @param scene 场景
   * @returns 检测到的障碍物列表
   */
  public scan(camera: THREE.PerspectiveCamera, scene: THREE.Scene): DetectedObstacle[] {
    const obstacles: DetectedObstacle[] = []
    const density = this.options.rayDensity
    const now = Date.now()

    // 在球面上均匀发射射线
    for (let i = 0; i < density; i++) {
      for (let j = 0; j < density * 2; j++) {
        // 球坐标
        const pitch = (i / density) * Math.PI - Math.PI / 2 // -π/2 ~ π/2
        const yaw = (j / (density * 2)) * Math.PI * 2 - Math.PI // -π ~ π

        // 转为方向向量
        const direction = new THREE.Vector3(
          Math.cos(pitch) * Math.sin(yaw),
          Math.sin(pitch),
          Math.cos(pitch) * Math.cos(yaw)
        ).normalize()

        this.raycaster.set(camera.position, direction)

        const intersects = this.raycaster.intersectObjects(scene.children, true)

        for (const intersect of intersects) {
          // 跳过空间盒子本身（只关注内部物体）
          if (intersect.object.userData.type === 'spaceMesh') continue

          const id = `obs_${intersect.object.uuid}_${i}_${j}`
          const face = this.directionToFace(yaw, pitch)
          const dangerLevel = this.computeDangerLevel(intersect.distance)
          const type = this.classifyObstacle(intersect.object)

          const obstacle: DetectedObstacle = {
            id,
            position: intersect.point.clone(),
            distance: intersect.distance,
            type,
            dangerLevel,
            direction: {yaw, pitch},
            face,
            timestamp: now
          }

          obstacles.push(obstacle)
          this.detectedObstacles.set(id, obstacle)
        }
      }
    }

    return obstacles
  }

  /**
   * 更新注意力热力图
   * @param yaw 当前注视水平角
   * @param pitch 当前注视垂直角
   * @param deltaTime 距上次更新的时间间隔（ms）
   */
  public updateHeatmap(yaw: number, pitch: number, deltaTime?: number): void {
    const now = Date.now()
    const dt = deltaTime ?? (this.lastGazeUpdateTime > 0 ? now - this.lastGazeUpdateTime : 16)
    this.lastGazeUpdateTime = now

    const res = this.options.heatmapResolution

    // 将角度映射到网格索引
    const pitchIdx = Math.floor(((pitch + Math.PI / 2) / Math.PI) * res)
    const yawIdx = Math.floor(((yaw + Math.PI) / (2 * Math.PI)) * res * 2)

    const pi = Math.max(0, Math.min(res - 1, pitchIdx))
    const yi = Math.max(0, Math.min(res * 2 - 1, yawIdx))

    // 高斯扩散核（模拟注视区域的模糊扩散）
    const sigma = 2 // 网格单位
    for (let di = -3; di <= 3; di++) {
      for (let dj = -3; dj <= 3; dj++) {
        const ti = pi + di
        const tj = (yi + dj + res * 2) % (res * 2) // 水平方向环绕

        if (ti < 0 || ti >= res) continue

        const gaussWeight = Math.exp(-(di * di + dj * dj) / (2 * sigma * sigma))
        this.heatmapAccumulator[ti][tj] += gaussWeight * (dt / 1000)
        this.gazeTimeAccumulator[ti][tj] += dt * gaussWeight
      }
    }

    // 中心点访问计数
    this.visitCountAccumulator[pi][yi] += 1

    // 时间衰减
    this.applyDecay(dt / 1000)
  }

  /**
   * 应用时间衰减
   */
  private applyDecay(dtSeconds: number): void {
    const decay = Math.pow(this.options.gazeDecayFactor, dtSeconds)
    const res = this.options.heatmapResolution
    for (let i = 0; i < res; i++) {
      for (let j = 0; j < res * 2; j++) {
        this.heatmapAccumulator[i][j] *= decay
      }
    }
  }

  /**
   * 获取当前热力图数据
   * @returns 热力图网格
   */
  public getHeatmap(): HeatmapGrid {
    const res = this.options.heatmapResolution

    // 找到最大值用于归一化
    let maxIntensity = 0
    let totalGazeTime = 0
    for (let i = 0; i < res; i++) {
      for (let j = 0; j < res * 2; j++) {
        maxIntensity = Math.max(maxIntensity, this.heatmapAccumulator[i][j])
        totalGazeTime += this.gazeTimeAccumulator[i][j]
      }
    }

    // 归一化
    const data = this.heatmapAccumulator.map(row =>
      row.map(v => (maxIntensity > 0 ? v / maxIntensity : 0))
    )

    return {
      yawResolution: res * 2,
      pitchResolution: res,
      data,
      maxIntensity,
      totalGazeTime
    }
  }

  /**
   * 将热力图渲染为 Canvas 图像
   * @param width 画布宽度
   * @param height 画布高度
   * @returns 热力图 Canvas 元素
   */
  public renderHeatmapToCanvas(width = 720, height = 360): HTMLCanvasElement {
    const canvas = document.createElement('canvas')
    canvas.width = width
    canvas.height = height
    const ctx = canvas.getContext('2d')!

    const heatmap = this.getHeatmap()

    const cellW = width / heatmap.yawResolution
    const cellH = height / heatmap.pitchResolution

    for (let i = 0; i < heatmap.pitchResolution; i++) {
      for (let j = 0; j < heatmap.yawResolution; j++) {
        const intensity = heatmap.data[i][j]

        // 颜色映射：蓝(冷) → 绿 → 黄 → 红(热)
        const color = this.intensityToColor(intensity)
        ctx.fillStyle = color
        ctx.fillRect(j * cellW, i * cellH, cellW + 1, cellH + 1)
      }
    }

    return canvas
  }

  /**
   * 热度值到颜色的映射
   * 使用 Jet 色图: 蓝 → 青 → 绿 → 黄 → 红
   */
  private intensityToColor(intensity: number): string {
    const v = Math.max(0, Math.min(1, intensity))

    let r: number, g: number, b: number

    if (v < 0.25) {
      r = 0
      g = Math.round(255 * (v / 0.25))
      b = 255
    } else if (v < 0.5) {
      r = 0
      g = 255
      b = Math.round(255 * (1 - (v - 0.25) / 0.25))
    } else if (v < 0.75) {
      r = Math.round(255 * ((v - 0.5) / 0.25))
      g = 255
      b = 0
    } else {
      r = 255
      g = Math.round(255 * (1 - (v - 0.75) / 0.25))
      b = 0
    }

    const a = Math.max(0.1, v * 0.8) // 透明度与热度成正比
    return `rgba(${r},${g},${b},${a.toFixed(2)})`
  }

  /**
   * 执行安全评估
   * @returns 安全评估结果
   */
  public assessSafety(): SafetyAssessment {
    const obstacles = Array.from(this.detectedObstacles.values())

    // 按方向分组统计
    const dirScores: Record<string, number> = {
      front: 100,
      back: 100,
      left: 100,
      right: 100,
      up: 100,
      down: 100
    }

    let dangerCount = 0
    const recommendations: string[] = []

    for (const obs of obstacles) {
      const penalty = obs.dangerLevel * 20
      dirScores[obs.face] = Math.max(0, dirScores[obs.face] - penalty)

      if (obs.dangerLevel > 0.5) {
        dangerCount++
      }
    }

    // 总体安全分数
    const overallScore =
      Object.values(dirScores).reduce((sum, s) => sum + s, 0) / Object.keys(dirScores).length

    // 生成建议
    for (const [dir, score] of Object.entries(dirScores)) {
      if (score < 50) {
        recommendations.push(`${dir} 方向存在密集障碍物，建议避开该方向行驶`)
      }
    }

    if (dangerCount > 5) {
      recommendations.push('环境障碍物密度较高，建议降低移动速度')
    }

    if (overallScore > 80) {
      recommendations.push('当前环境安全性良好，可正常导航')
    }

    // 障碍物密度
    const obstacleDensity = obstacles.length / (4 * Math.PI) // 每球面弧度

    return {
      overallScore,
      directionalScores: dirScores,
      dangerCount,
      recommendations,
      obstacleDensity
    }
  }

  /**
   * 将方向角映射到面
   */
  private directionToFace(yaw: number, pitch: number): DetectedObstacle['face'] {
    // 垂直方向优先判断
    if (pitch > Math.PI / 4) return 'up'
    if (pitch < -Math.PI / 4) return 'down'

    // 水平方向
    const absYaw = Math.abs(yaw)
    if (absYaw < Math.PI / 4) return 'front'
    if (absYaw > (3 * Math.PI) / 4) return 'back'
    if (yaw > 0) return 'right'
    return 'left'
  }

  /**
   * 根据距离计算危险等级
   */
  private computeDangerLevel(distance: number): number {
    if (distance <= 0) return 1
    if (distance >= this.options.dangerDistanceThreshold * 3) return 0
    // 指数衰减
    return Math.exp(-distance / this.options.dangerDistanceThreshold)
  }

  /**
   * 根据 Three.js 对象属性分类障碍物类型
   */
  private classifyObstacle(object: THREE.Object3D): ObstacleType {
    const userData = object.userData
    if (userData.type === 'tipSprite') {
      return userData.tip?.targetSpaceId ? ObstacleType.NAVIGATION : ObstacleType.POINT_OF_INTEREST
    }
    if (userData.cursor === 'pointer') return ObstacleType.INTERACTIVE
    if (object.type === 'Sprite') return ObstacleType.POINT_OF_INTEREST
    return ObstacleType.STATIC
  }

  /**
   * 获取特定方向上最近的障碍物
   * @param yaw 水平角
   * @param pitch 垂直角
   * @param angleThreshold 角度容差（弧度）
   * @returns 最近障碍物或 null
   */
  public getNearestObstacle(
    yaw: number,
    pitch: number,
    angleThreshold = Math.PI / 6
  ): DetectedObstacle | null {
    let nearest: DetectedObstacle | null = null
    let minDist = Infinity

    for (const [, obs] of this.detectedObstacles) {
      let dYaw = obs.direction.yaw - yaw
      while (dYaw > Math.PI) dYaw -= 2 * Math.PI
      while (dYaw < -Math.PI) dYaw += 2 * Math.PI
      const dPitch = obs.direction.pitch - pitch

      const angularDist = Math.sqrt(dYaw * dYaw + dPitch * dPitch)
      if (angularDist <= angleThreshold && obs.distance < minDist) {
        minDist = obs.distance
        nearest = obs
      }
    }

    return nearest
  }

  /**
   * 获取热力图上的高热度区域
   * @param threshold 热度阈值 0~1
   * @returns 高热度点列表
   */
  public getHotspots(threshold = 0.7): HeatmapPoint[] {
    const heatmap = this.getHeatmap()
    const hotspots: HeatmapPoint[] = []
    const res = this.options.heatmapResolution

    for (let i = 0; i < res; i++) {
      for (let j = 0; j < res * 2; j++) {
        if (heatmap.data[i][j] >= threshold) {
          const pitch = (i / res) * Math.PI - Math.PI / 2
          const yaw = (j / (res * 2)) * Math.PI * 2 - Math.PI

          hotspots.push({
            yaw,
            pitch,
            intensity: heatmap.data[i][j],
            gazeTime: this.gazeTimeAccumulator[i][j],
            visitCount: this.visitCountAccumulator[i][j]
          })
        }
      }
    }

    // 按热度降序排列
    hotspots.sort((a, b) => b.intensity - a.intensity)

    return hotspots
  }

  /**
   * 清除检测数据
   */
  public clearObstacles(): void {
    this.detectedObstacles.clear()
  }

  /**
   * 重置热力图
   */
  public resetHeatmap(): void {
    this.initHeatmapGrid()
    this.lastGazeUpdateTime = 0
  }

  /**
   * 获取检测统计
   */
  public getStats(): {
    totalObstacles: number
    obstaclesByType: Record<string, number>
    obstaclesByFace: Record<string, number>
    avgDangerLevel: number
  } {
    const obstacles = Array.from(this.detectedObstacles.values())
    const byType: Record<string, number> = {}
    const byFace: Record<string, number> = {}
    let totalDanger = 0

    for (const obs of obstacles) {
      byType[obs.type] = (byType[obs.type] ?? 0) + 1
      byFace[obs.face] = (byFace[obs.face] ?? 0) + 1
      totalDanger += obs.dangerLevel
    }

    return {
      totalObstacles: obstacles.length,
      obstaclesByType: byType,
      obstaclesByFace: byFace,
      avgDangerLevel: obstacles.length > 0 ? totalDanger / obstacles.length : 0
    }
  }

  /**
   * 销毁
   */
  public destroy(): void {
    this.detectedObstacles.clear()
    this.heatmapAccumulator = []
    this.gazeTimeAccumulator = []
    this.visitCountAccumulator = []
  }
}
