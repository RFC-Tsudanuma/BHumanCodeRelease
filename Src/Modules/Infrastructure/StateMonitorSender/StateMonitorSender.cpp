/**
 * @file StateMonitorSender.cpp
 *
 * This file implements a module that sends the estimated world state together with the
 * ground truth of the same frame as JSON via UDP to Util/state_monitor.py.
 * The units are mm, rad, and ms. "Local" means relative to the robot.
 */

#include "StateMonitorSender.h"
#include "Framework/Settings.h"
#include "Platform/BHAssert.h"
#include "Streaming/TypeRegistry.h"
#include <cmath>
#include <sstream>

MAKE_MODULE(StateMonitorSender);

namespace
{
  std::string json(float value)
  {
    // Python's json module accepts NaN, but not the "nan" and "inf" printed by streams.
    return std::isfinite(value) ? std::to_string(value) : "NaN";
  }

  std::string json(const Vector2f& v) {return "[" + json(v.x()) + "," + json(v.y()) + "]";}

  std::string json(const Pose2f& p)
  {
    return "[" + json(p.translation.x()) + "," + json(p.translation.y()) + "," + json(static_cast<float>(p.rotation)) + "]";
  }

  template<typename List, typename ToJson> std::string json(const List& list, const ToJson& toJson)
  {
    std::string result;
    for(const auto& element : list)
      result += (result.empty() ? "" : ",") + toJson(element);
    return "[" + result + "]";
  }

  template<typename Enum> std::string name(Enum value) {return std::string("\"") + TypeRegistry::getEnumName(value) + "\"";}
}

StateMonitorSender::StateMonitorSender()
{
  VERIFY(socket.setBlocking(false));
  VERIFY(socket.setTarget("127.0.0.1", port));
}

void StateMonitorSender::update(DummyRepresentation&)
{
  const FieldDimensions& f = theFieldDimensions;
  const GroundTruthWorldState& truth = theGroundTruthWorldState;
  const auto player = [](const auto& p) {return json(p.pose);};

  std::ostringstream s;
  s << "{\"team\":" << Global::getSettings().teamNumber
    << ",\"player\":" << Global::getSettings().playerNumber
    << ",\"time\":" << theFrameInfo.time
    << ",\"field\":{\"length\":" << 2.f * f.xPosOpponentGoalLine << ",\"width\":" << 2.f * f.yPosLeftTouchline
    << ",\"border_x\":" << f.xPosOpponentFieldBorder << ",\"border_y\":" << f.yPosLeftFieldBorder
    << ",\"goal_width\":" << 2.f * f.yPosLeftGoal << ",\"goal_depth\":" << f.xPosOpponentGoal - f.xPosOpponentGoalLine
    << ",\"penalty_x\":" << f.xPosOpponentPenaltyArea << ",\"penalty_y\":" << f.yPosLeftPenaltyArea
    << ",\"goal_area_x\":" << f.xPosOpponentGoalArea << ",\"goal_area_y\":" << f.yPosLeftGoalArea
    << ",\"penalty_mark_x\":" << f.xPosOpponentPenaltyMark << ",\"circle_radius\":" << f.centerCircleRadius << "}";

  // Status
  s << ",\"game_state\":" << name(theGameState.state)
    << ",\"game_phase\":" << name(theGameState.phase)
    << ",\"ms_remaining\":" << -theFrameInfo.getTimeSince(theGameState.timeWhenPhaseEnds)
    << ",\"player_state\":" << name(theGameState.playerState)
    << ",\"team_color\":" << name(theGameState.color())
    << ",\"role\":" << name(theStrategyStatus.role)
    << ",\"position\":" << name(theStrategyStatus.position)
    << ",\"motion\":" << name(theMotionRequest.motion)
    << ",\"team_messages\":" << json(theTeamData.teammates, [this](const Teammate& t)
       {
         return "[" + std::to_string(t.number) + "," + std::to_string(theFrameInfo.getTimeSince(t.theFrameInfo.time)) + "]";
       });

  // Estimates
  s << ",\"pose\":" << json(static_cast<const Pose2f&>(theRobotPose))
    << ",\"pose_quality\":" << name(theRobotPose.quality)
    << ",\"pose_std\":" << json(theRobotPose.getTranslationalStandardDeviation())
    << ",\"hypotheses\":" << json(theSelfLocalizationHypotheses.hypotheses, [](const SelfLocalizationHypotheses::Hypothesis& h)
       {
         return "[" + json(h.pose) + "," + json(h.validity) + "]";
       });
  if(theBallModel.timeWhenLastSeen)
    s << ",\"ball\":{\"local\":" << json(theBallModel.estimate.position)
      << ",\"velocity\":" << json(theBallModel.estimate.velocity)
      << ",\"age\":" << theFrameInfo.getTimeSince(theBallModel.timeWhenLastSeen)
      << ",\"seen_percentage\":" << static_cast<int>(theBallModel.seenPercentage) << "}";
  if(theBallPercept.status == BallPercept::seen)
    s << ",\"ball_percept\":" << json(theBallPercept.positionOnField);
  if(theTeamBallModel.isValid)
    s << ",\"team_ball\":" << json(theTeamBallModel.position);
  s << ",\"obstacles\":" << json(theObstacleModel.obstacles, [](const Obstacle& o)
       {
         return "[" + json(o.center) + "," + name(o.type) + "]";
       })
    << ",\"global_teammates\":" << json(theGlobalTeammatesModel.teammates, [](const GlobalTeammatesModel::TeammateEstimate& t)
       {
         return "[" + json(t.pose) + "," + std::to_string(t.playerNumber) + "]";
       })
    << ",\"global_opponents\":" << json(theGlobalOpponentsModel.opponents, [](const GlobalOpponentsModel::OpponentEstimate& o)
       {
         return json(o.position);
       })
    << ",\"lines\":" << json(theLinesPercept.lines, [](const LinesPercept::Line& l)
       {
         return "[" + json(l.firstField) + "," + json(l.lastField) + "]";
       });

  // Motion target
  if(theMotionRequest.motion == MotionRequest::walkToPose)
    s << ",\"walk_target\":" << json(theMotionRequest.walkTarget);
  if(theMotionRequest.motion == MotionRequest::walkToBallAndKick || theMotionRequest.motion == MotionRequest::dribble)
    s << ",\"kick\":{\"direction\":" << json(static_cast<float>(theMotionRequest.targetDirection))
      << ",\"length\":" << json(theMotionRequest.kickLength)
      << ",\"type\":" << name(theMotionRequest.kickType) << "}";
  if(theMotionRequest.isWalking())
    s << ",\"path\":" << json(theMotionRequest.obstacleAvoidance.path, [](const MotionRequest::ObstacleAvoidance::PathSegment& p)
       {
         return "[" + json(p.obstacle.center) + "," + json(p.obstacle.radius) + "]";
       });

  // Ground truth of the same frame. It is empty until the first packet was received.
  if(!truth.balls.empty())
    s << ",\"truth\":{\"pose\":" << json(truth.ownPose)
      << ",\"ball\":" << json(Vector2f(truth.balls[0].position.head<2>()))
      << ",\"ball_velocity\":" << json(Vector2f(truth.balls[0].velocity.head<2>()))
      << ",\"teammates\":" << json(truth.ownTeamPlayers, player)
      << ",\"opponents\":" << json(truth.opponentTeamPlayers, player) << "}";
  s << "}";

  // It does not matter whether somebody is listening.
  const std::string data = s.str();
  static_cast<void>(socket.write(data.data(), static_cast<int>(data.size())));
}
