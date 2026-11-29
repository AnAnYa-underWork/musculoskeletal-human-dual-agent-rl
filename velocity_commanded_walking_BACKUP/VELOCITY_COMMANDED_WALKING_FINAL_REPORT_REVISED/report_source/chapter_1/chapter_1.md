# CHAPTER 1 — INTRODUCTION

## 1.1 Introduction to the Problem Domain

Human walking emerges from the interaction of skeletal geometry, joint constraints, muscle–tendon forces, contact with the ground, and feedback control. A predictive simulation must respect this coupled dynamics. Velocity-commanded walking adds a task-level input: the controller is asked to move at a specified forward speed while maintaining an upright, viable gait. It is a demanding continuous-control problem because small errors in muscle coordination and contact timing can cause loss of balance.

## 1.2 Background and Motivation

Reinforcement learning (RL) provides a way to learn feedback policies through repeated interaction with a physics simulator. It is attractive when the relation between hundreds of muscle excitations and whole-body locomotion is difficult to hand-code. MuJoCo supplies forward dynamics, contact handling, tendon and actuator dynamics; the project wraps the original MS-Human-700 musculoskeletal model in a command-conditioned environment. This is simulation research, not a claim of validated clinical or hardware performance.

## 1.3 Problem Statement

Given proprioceptive observations and a positive target forward velocity, learn a policy that produces muscle excitation commands yielding sustained, forward, balanced walking across a range of target speeds. A policy only completes the task if it both follows the command and remains upright for a meaningful duration. The available evidence does not satisfy that success condition: all 100 deterministic evaluation episodes across four checkpoints ended in excessive pitch.

## 1.4 Project Objectives

The objectives were to formulate the control task as an MDP; implement a continuous-action PPO controller; use the original 3D MS-Human-700 walking XML; compare the baseline with learning-rate and entropy-coefficient variants; then attempt a stability-oriented configuration with a curriculum and modified posture reward; and preserve training, evaluation, checkpoint and video evidence. The achieved outcome is a tested pipeline and comparative evidence, not verified stable walking.

## 1.5 Scope of the Project

This report covers only velocity-commanded walking. It does not cover squatting or sit-to-stand tasks. The evaluation is in MuJoCo only, with fixed simulation conditions and deterministic action selection. No physical human, robot, or hardware transfer experiment was performed. The model file is `MS-Human-700-Walking.xml`, a walking-specific derivative within the MS-Human-700 model family; the included XML references the family’s body, contact, tendon and muscle definitions.

## 1.6 Proposed Solution — Overview

The system samples a command, constructs a 679-dimensional observation, and uses an MLP actor to sample 578 bounded muscle actions. Actions are smoothed and mapped to the model actuator control ranges. A reward combines velocity tracking, posture, gait/contact pattern, stability, effort/smoothness and a fall cost. PPO updates the actor–critic from on-policy rollouts. Validation uses checkpoints and episode-level evaluation, including command-conditioned forward velocity, duration, displacement, walking success and termination reason.

## 1.7 Organisation of the Report

Chapter 2 reviews RL and musculoskeletal locomotion literature. Chapter 3 formulates the MDP and reward. Chapter 4 explains PPO, policy architecture and exploration. Chapter 5 describes the source implementation and model. Chapter 6 documents experiments and evaluation protocol. Chapter 7 presents results, plots and limitations. Chapter 8 states the conclusion and next steps. Appendices identify the reproducible source package, configurations, supplementary evidence, videos and unresolved information.