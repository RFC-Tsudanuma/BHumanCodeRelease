/**
 * @file StateMonitorSender.h
 *
 * This file declares a module that sends the estimated world state together with the
 * ground truth of the same frame as JSON via UDP to Util/state_monitor.py. It is only
 * used by the MuJoCoOracle scenario (see Src/Apps/BHumanMuJoCo), because it needs both
 * the state estimators and GroundTruthWorldState.
 */

#pragma once

#include "Framework/Module.h"
#include "Network/UdpComm.h"
#include "Representations/BehaviorControl/StrategyStatus.h"
#include "Representations/Communication/TeamData.h"
#include "Representations/Configuration/FieldDimensions.h"
#include "Representations/Infrastructure/DummyRepresentation.h"
#include "Representations/Infrastructure/FrameInfo.h"
#include "Representations/Infrastructure/GameState.h"
#include "Representations/Infrastructure/GroundTruthWorldState.h"
#include "Representations/Modeling/BallModel.h"
#include "Representations/Modeling/GlobalOpponentsModel.h"
#include "Representations/Modeling/GlobalTeammatesModel.h"
#include "Representations/Modeling/ObstacleModel.h"
#include "Representations/Modeling/RobotPose.h"
#include "Representations/Modeling/SelfLocalizationHypotheses.h"
#include "Representations/Modeling/TeamBallModel.h"
#include "Representations/MotionControl/MotionRequest.h"
#include "Representations/Perception/BallPercepts/BallPercept.h"
#include "Representations/Perception/FieldPercepts/LinesPercept.h"

MODULE(StateMonitorSender,
{,
  REQUIRES(BallModel),
  REQUIRES(BallPercept),
  REQUIRES(FieldDimensions),
  REQUIRES(FrameInfo),
  REQUIRES(GameState),
  REQUIRES(GlobalOpponentsModel),
  REQUIRES(GlobalTeammatesModel),
  REQUIRES(GroundTruthWorldState),
  REQUIRES(LinesPercept),
  REQUIRES(MotionRequest),
  REQUIRES(ObstacleModel),
  REQUIRES(RobotPose),
  REQUIRES(SelfLocalizationHypotheses),
  REQUIRES(StrategyStatus),
  REQUIRES(TeamBallModel),
  REQUIRES(TeamData),
  PROVIDES(DummyRepresentation),
});

class StateMonitorSender : public StateMonitorSenderBase
{
  static constexpr int port = 13950; /**< All robots send to this port, see Util/state_monitor.py. */
  UdpComm socket;

  void update(DummyRepresentation&) override;

public:
  StateMonitorSender();
};
