// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 zeroxbee
// ============================================================================
// VanityPlate frontend (app.cpp): key generation, the search with re-seeding
// (hops), combining, the independent check (src/verify/) and the wallet
// import lines.
// main.cpp runs it unless the engine mode (-z <public key>) is asked for.
// ============================================================================
#pragma once

class Dispatcher;

int appMain(int argc, char* argv[]);

// From main.cpp, shared with the engine mode:
int  listDevices();
bool bindDevice(int deviceId, bool lowCpu);       // checks + cudaSetDevice, prints the GPU line
void setActiveDispatcher(Dispatcher* d);          // the one Ctrl+C stops
